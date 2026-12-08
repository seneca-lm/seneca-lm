"""Local DiLoCo Inner-Loop Trainer with Pause/Resume Snapshot & Int8+Zstd Delta Upload."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import random
import time
from typing import Callable

import numpy as np
import torch

from seneca.client.autocalib import CalibrationPlan, HardwareProfile
from seneca.shared.codec import compute_delta, encode_delta_bytes
from seneca.shared.models import SenecaLoopedLM
from seneca.shared.optim import build_muon_adamw


@dataclass
class InnerTrainResult:
    delta_bytes: bytes
    delta_sha256: str
    mean_loss: float
    tokens_processed: int
    tok_per_sec: float
    steps_completed: int
    paused: bool = False


def load_token_shard(path: Path, vocab_size: int) -> np.ndarray:
    """Loads a uint16 flat token shard (or generates deterministic synthetic tokens if empty)."""
    if path.is_file() and path.stat().st_size >= 64:
        arr = np.fromfile(str(path), dtype=np.uint16)
        return arr % vocab_size
    rng = np.random.default_rng(42)
    return rng.integers(0, vocab_size, size=65_536, dtype=np.uint16)


def benchmark_gpu_tok_per_sec(
    model: SenecaLoopedLM,
    hw: HardwareProfile,
    plan: CalibrationPlan,
    warmup_micros: int = 1,
    timed_micros: int = 3,
) -> float:
    """Runs a quick ~3-5s forward+backward micro-benchmark on a new GPU without mutating weights.

    Returns measured real training throughput (tok/s) so the Coordinator can size local
    sub-shards to finish within ~20-25 minutes (preventing staleness rejects on slower GPUs).
    """
    device = torch.device(hw.device_str)
    model = model.to(device)
    if plan.grad_checkpointing and hw.vram_gb >= 28.0 and hw.backend in ("cuda", "rocm") and plan.dtype_name != "float32":
        model.grad_checkpointing = "half"
    else:
        model.grad_checkpointing = plan.grad_checkpointing
    model.train()

    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(plan.dtype_name, torch.float32)
    use_amp = hw.backend in ("cuda", "rocm") and amp_dtype != torch.float32
    seq_len = min(plan.seq_len, model.cfg.context)

    model._get_rope(seq_len, device)
    model._get_swa_mask(seq_len, device)

    def _sync():
        if hw.backend in ("cuda", "rocm") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hw.backend == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    x = torch.randint(0, model.cfg.vocab_size, (plan.micro_batch, seq_len), dtype=torch.long, device=device)
    y = torch.randint(0, model.cfg.vocab_size, (plan.micro_batch, seq_len), dtype=torch.long, device=device)

    def _run_one():
        model.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, targets=y, return_logits=False)
        else:
            _, loss = model(x, targets=y, return_logits=False)
        loss.backward()

    try:
        for _ in range(max(1, warmup_micros)):
            _run_one()
        _sync()
        t0 = time.perf_counter()
        n_timed = max(1, timed_micros)
        for _ in range(n_timed):
            _run_one()
        _sync()
        elapsed = max(1e-3, time.perf_counter() - t0)
        tokens_total = n_timed * plan.micro_batch * seq_len
        # Discount ~8% for optimizer step + dataloader overhead in real inner rounds
        return round((tokens_total / elapsed) * 0.92, 1)
    finally:
        model.zero_grad(set_to_none=True)
        if hw.backend in ("cuda", "rocm") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_inner_diloco_round(
    model: SenecaLoopedLM,
    tokens: np.ndarray,
    hw: HardwareProfile,
    plan: CalibrationPlan,
    inner_steps: int,
    inner_lr: float = 3e-4,
    weight_decay: float = 0.05,
    optimizer_name: str = "auto",
    variable_loops: bool | None = None,
    pause_check: Callable[[], bool] | None = None,
    heartbeat_cb: Callable[[int, float, float], None] | None = None,
    resume_path: Path | None = None,
) -> InnerTrainResult:
    """Executes H local inner steps (Muon+AdamW for v4 / AdamW for legacy) and returns Int8+Zstd delta."""
    device = torch.device(hw.device_str)
    model = model.to(device)
    # With Chunked CE saving ~6 GB VRAM, 32 GB GPUs use selective ("half") checkpointing -> ~25% faster backward!
    if plan.grad_checkpointing and hw.vram_gb >= 28.0 and hw.backend in ("cuda", "rocm") and plan.dtype_name != "float32":
        model.grad_checkpointing = "half"
    else:
        model.grad_checkpointing = plan.grad_checkpointing
    model.train()

    start_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    use_muon = (optimizer_name == "muon") or (optimizer_name == "auto" and bool(model.cfg.use_loop_film))
    if use_muon:
        optimizer = build_muon_adamw(model, adamw_lr=inner_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=inner_lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    warmup_steps = min(10, max(1, inner_steps // 8)) if inner_steps >= 16 else 0

    var_env = os.getenv("SENECA_VARIABLE_LOOPS", "0").strip().lower()
    use_var_loops = (
        (var_env in ("1", "true", "yes") and bool(model.cfg.use_loop_film and model.cfg.max_loops > model.cfg.min_loops))
        if variable_loops is None
        else bool(variable_loops)
    )
    loop_rng = random.Random(2026 + inner_steps)

    start_step = 0
    if resume_path is not None and resume_path.is_file():
        snap = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        model.load_state_dict(snap["model"])
        optimizer.load_state_dict(snap["optimizer"])
        start_step = int(snap.get("step", 0))

    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(plan.dtype_name, torch.float32)
    use_amp = hw.backend in ("cuda", "rocm") and amp_dtype != torch.float32
    # Enable GradScaler for fp16 on CUDA/ROCm; bf16 and MPS/CPU fp32 run unscaled
    scaler = torch.amp.GradScaler("cuda", enabled=(hw.backend in ("cuda", "rocm") and amp_dtype == torch.float16))

    seq_len = min(plan.seq_len, model.cfg.context)
    n_tok = len(tokens)
    cursor = (start_step * plan.grad_accum * plan.micro_batch * seq_len) % max(1, n_tok - seq_len - 2)

    # Pre-warm RoPE & SWA caches on device before optional torch.compile (prevents graph breaks)
    model._get_rope(seq_len, device)
    model._get_swa_mask(seq_len, device)

    compile_env = os.getenv("SENECA_COMPILE", "auto").strip().lower()
    use_compile = (
        hasattr(torch, "compile")
        and os.name != "nt"
        and (
            (compile_env in ("1", "true", "yes") and hw.backend in ("cuda", "rocm"))
            or (compile_env == "auto" and hw.backend == "cuda")
        )
    )
    compiled_fresh = False
    if use_compile and not getattr(model, "_seneca_blocks_compiled", False):
        try:
            # Per-block in-place compile: fuses RMSNorm/RoPE/SwiGLU/QK-Norm in ~15s (avoids 36-layer v0-checkpoint compile explosion!)
            print("[SENECA] Compiling transformer blocks in-place (one-time ~15-25s warmup)...", flush=True)
            torch._dynamo.config.cache_size_limit = 32
            for blk in list(model.entry_blocks) + list(model.core_blocks) + list(model.exit_blocks):
                blk.compile()
            setattr(model, "_seneca_blocks_compiled", True)
            compiled_fresh = True
        except Exception as exc:
            print(f"[SENECA] Per-block compile skipped ({exc}); using eager mode.", flush=True)
    forward_model: torch.nn.Module = model

    max_loops_env = os.getenv("SENECA_MAX_TRAIN_LOOPS", "2").strip()
    max_loops_cap = int(max_loops_env) if max_loops_env.isdigit() and int(max_loops_env) >= 1 else None

    t0 = time.perf_counter()
    t_steady: float | None = None
    tokens_steady = 0
    tokens_done = 0
    loss_sum = 0.0
    steps_done = start_step
    paused = False

    for step in range(start_step, inner_steps):
        if pause_check is not None and pause_check():
            paused = True
            if resume_path is not None:
                resume_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, str(resume_path))
            break

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_loops = model.sample_train_loops(loop_rng, max_loops_cap=max_loops_cap) if use_var_loops else model.cfg.n_loops
        step_tokens = 0
        for _micro_idx in range(plan.grad_accum):
            xs, ys = [], []
            for _b in range(plan.micro_batch):
                if cursor + seq_len + 1 >= n_tok:
                    cursor = 0
                chunk = tokens[cursor : cursor + seq_len + 1].astype(np.int64)
                cursor += seq_len
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
            x_t = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
            y_t = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)

            # Chunked Cross-Entropy (return_logits=False) cuts logits peak VRAM from 6 GB -> 96 MB!
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = forward_model(
                        x_t, y_t, n_loops=step_loops, deep_supervision=False, run_mtp=True, return_logits=False
                    )
                    loss_scaled = loss / plan.grad_accum
            else:
                _, loss = forward_model(
                    x_t, y_t, n_loops=step_loops, deep_supervision=False, run_mtp=True, return_logits=False
                )
                loss_scaled = loss / plan.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            step_loss += float(loss.detach().item()) / plan.grad_accum
            step_tokens += int(x_t.numel())

        # Short cold-start linear inner warmup prevents uncalibrated AdamW/Muon variance spikes on Steps 1..10
        if warmup_steps > 0:
            lr_mult = (0.15 + 0.85 * ((step + 1) / warmup_steps)) if step < warmup_steps else 1.0
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * lr_mult

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        tokens_done += step_tokens
        if t_steady is not None:
            tokens_steady += step_tokens
        elif compiled_fresh and step == start_step:
            # Start steady-state tok/s timer right after one-time Step-1 compile finishes
            t_steady = time.perf_counter()
            tokens_steady = 0

        loss_sum += step_loss
        steps_done = step + 1
        if t_steady is not None and tokens_steady > 0:
            cur_tps = tokens_steady / max(1e-3, time.perf_counter() - t_steady)
        else:
            cur_tps = tokens_done / max(1e-3, time.perf_counter() - t0)
        if heartbeat_cb is not None and (steps_done == 1 or steps_done % 10 == 0 or steps_done == inner_steps):
            heartbeat_cb(steps_done, step_loss, cur_tps)

    if not paused and resume_path is not None and resume_path.is_file():
        resume_path.unlink(missing_ok=True)

    elapsed = max(1e-3, time.perf_counter() - t0)
    mean_loss = loss_sum / max(1, steps_done - start_step)
    tok_s = tokens_done / elapsed

    delta = compute_delta(start_state, model.state_dict())
    blob, sha256 = encode_delta_bytes(delta)
    return InnerTrainResult(
        delta_bytes=blob,
        delta_sha256=sha256,
        mean_loss=mean_loss,
        tokens_processed=tokens_done,
        tok_per_sec=tok_s,
        steps_completed=steps_done,
        paused=paused,
    )
