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
from seneca.shared.optim import CPUOffloadMuonAdamW, build_muon_adamw, prepare_model_for_low_vram


@dataclass
class InnerTrainResult:
    delta_bytes: bytes
    delta_sha256: str
    mean_loss: float
    tokens_processed: int
    tok_per_sec: float
    steps_completed: int
    paused: bool = False
    optimizer_used: str = ""


def resolve_low_vram(
    hw: HardwareProfile,
    dtype_name: str,
    explicit_low_vram: bool | None = None,
) -> bool:
    """Unified Stage-D Low-VRAM decision shared across CLI, autocalibration, benchmark, and trainer."""
    if hw.backend not in ("cuda", "rocm") or dtype_name != "bfloat16":
        return False
    env_val = os.getenv("SENECA_LOW_VRAM", "auto").strip().lower()
    if env_val in ("0", "false", "no", "off"):
        return False
    if env_val in ("1", "true", "yes", "on"):
        return True
    if explicit_low_vram is not None:
        return bool(explicit_low_vram)
    return hw.vram_gb > 0 and hw.vram_gb <= 10.5


def load_token_shard(path: Path, vocab_size: int, allow_synthetic: bool = False) -> np.ndarray:
    """Loads a verified uint16 flat token shard.

    Refuses to fabricate synthetic random tokens in production; synthetic data is only allowed
    when `allow_synthetic=True` or `SENECA_ALLOW_SYNTHETIC=1` is explicitly set for local dev tests.
    """
    if path.is_file() and path.stat().st_size >= 64:
        arr = np.fromfile(str(path), dtype=np.uint16)
        if arr.size >= 32:
            return arr % vocab_size
    env_syn = os.getenv("SENECA_ALLOW_SYNTHETIC", "0").strip().lower() in ("1", "true", "yes")
    if allow_synthetic or env_syn:
        rng = np.random.default_rng(42)
        return rng.integers(0, vocab_size, size=65_536, dtype=np.uint16)
    raise RuntimeError(
        f"Training shard missing or corrupted: {path} "
        f"(size={path.stat().st_size if path.is_file() else 0} bytes). "
        "Refusing synthetic random-token fallback in production."
    )


def benchmark_gpu_tok_per_sec(
    model: SenecaLoopedLM,
    hw: HardwareProfile,
    plan: CalibrationPlan,
    warmup_micros: int = 1,
    timed_micros: int = 3,
    low_vram: bool | None = None,
) -> float:
    """Runs a quick ~3-5s forward+backward micro-benchmark on a new GPU without mutating weights.

    Returns measured real training throughput (tok/s) so the Coordinator can size local
    sub-shards to finish within ~20-25 minutes (preventing staleness rejects on slower GPUs).
    """
    device = torch.device(hw.device_str)
    use_low_vram = resolve_low_vram(hw, plan.dtype_name, explicit_low_vram=low_vram)
    is_bd = bool(getattr(model.cfg, "use_block_diffusion", False))
    if use_low_vram:
        prepare_model_for_low_vram(model, device, weight_dtype=torch.bfloat16)
        model.grad_checkpointing = True
    else:
        model = model.to(device)
        if (
            plan.grad_checkpointing
            and not is_bd
            and hw.vram_gb >= 28.0
            and hw.backend in ("cuda", "rocm")
            and plan.dtype_name != "float32"
        ):
            model.grad_checkpointing = "half"
        else:
            model.grad_checkpointing = plan.grad_checkpointing
    model.train()

    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(plan.dtype_name, torch.float32)
    use_amp = hw.backend in ("cuda", "rocm") and amp_dtype != torch.float32
    seq_len = min(plan.seq_len, model.cfg.context)
    eff_micro = max(1, plan.micro_batch // 2) if (is_bd and plan.micro_batch >= 2) else plan.micro_batch

    model._get_rope(seq_len, device)
    model._get_swa_mask(seq_len, device)

    def _sync():
        if hw.backend in ("cuda", "rocm") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hw.backend == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    x = torch.randint(0, model.cfg.vocab_size, (eff_micro, seq_len), dtype=torch.long, device=device)
    y = torch.randint(0, model.cfg.vocab_size, (eff_micro, seq_len), dtype=torch.long, device=device)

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
        tokens_total = n_timed * eff_micro * seq_len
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
    optimizer_name: str = "muon",
    variable_loops: bool | None = None,
    pause_check: Callable[[], bool] | None = None,
    heartbeat_cb: Callable[[int, float, float], None] | None = None,
    resume_path: Path | None = None,
    low_vram: bool | None = None,
    subshard_offset_tokens: int = 0,
    subshard_tokens: int | None = None,
) -> InnerTrainResult:
    """Executes H local inner steps with an explicit, architecture-independent optimizer and returns Int8+Zstd delta."""
    device = torch.device(hw.device_str)
    use_low_vram = resolve_low_vram(hw, plan.dtype_name, explicit_low_vram=low_vram)
    is_bd = bool(getattr(model.cfg, "use_block_diffusion", False))

    start_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    if use_low_vram:
        prepare_model_for_low_vram(model, device, weight_dtype=torch.bfloat16)
        model.grad_checkpointing = True
        eff_micro_batch = max(1, plan.micro_batch // 2) if (is_bd and plan.micro_batch >= 2) else max(1, plan.micro_batch)
        eff_grad_accum = max(1, round(plan.effective_batch_tokens / max(1, eff_micro_batch * plan.seq_len)))
    else:
        model = model.to(device)
        # With Chunked CE saving ~6 GB VRAM, 32 GB GPUs use selective ("half") checkpointing -> ~25% faster backward!
        # Block-Diffusion runs 2*T concatenated [noisy | clean] streams, so keep full checkpointing + halved micro_batch.
        if (
            plan.grad_checkpointing
            and not is_bd
            and hw.vram_gb >= 28.0
            and hw.backend in ("cuda", "rocm")
            and plan.dtype_name != "float32"
        ):
            model.grad_checkpointing = "half"
        else:
            model.grad_checkpointing = plan.grad_checkpointing
        eff_micro_batch = max(1, plan.micro_batch // 2) if (is_bd and plan.micro_batch >= 2) else plan.micro_batch
        eff_grad_accum = plan.grad_accum * max(1, plan.micro_batch // eff_micro_batch)
    model.train()

    # Decoupled from `use_loop_film`: default & "auto" both select Muon+AdamW consistently across ALL presets
    # (including Dense baselines), unless "adamw" is explicitly requested in the RunManifest.
    opt_key = (optimizer_name or "muon").strip().lower()
    use_muon = opt_key in ("muon", "auto")
    if use_low_vram:
        optimizer = CPUOffloadMuonAdamW(
            model,
            adamw_lr=inner_lr,
            weight_decay=weight_decay,
            compute_device=device,
            use_muon=use_muon,
            initial_fp32_state=start_state,
        )
        optimizer_used = "CPUOffloadMuonAdamW" if use_muon else "CPUOffloadAdamW"
    elif use_muon:
        optimizer = build_muon_adamw(model, adamw_lr=inner_lr, weight_decay=weight_decay)
        optimizer_used = "MuonAdamW"
    else:
        decay_p, nodecay_p = [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "emb" in pname or "lm_head" in pname or "engram" in pname or "mor_router" in pname or "loop_film" in pname or "norm" in pname:
                nodecay_p.append(param)
            else:
                decay_p.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": weight_decay},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=inner_lr,
            betas=(0.9, 0.95),
        )
        optimizer_used = "AdamW"
    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]

    # Persistent local AdamW second-moment (`exp_avg_sq`) warm-start across DiLoCo rounds on the same worker:
    # avoids throwing away curvature estimates every 80 steps (0 bytes bandwidth, resets 1st moment cleanly).
    warm_cache: dict[str, torch.Tensor] | None = getattr(model, "_seneca_warm_exp_avg_sq", None)
    warm_started = False
    if warm_cache and not (resume_path is not None and resume_path.is_file()):
        warm_step = 20
        beta2_default = 0.95
        b2_corr = 1.0 - (beta2_default ** warm_step)
        param_by_id = {id(p): name for name, p in model.named_parameters()}
        restored = 0
        for group in optimizer.param_groups:
            if group.get("use_muon", False):
                continue
            b2 = float(group.get("betas", (0.9, 0.95))[1])
            corr = 1.0 - (b2 ** warm_step)
            for p in group["params"]:
                pname = param_by_id.get(id(p))
                if pname and pname in warm_cache and tuple(warm_cache[pname].shape) == tuple(p.shape):
                    st = optimizer.state.setdefault(p, {}) if isinstance(optimizer, CPUOffloadMuonAdamW) else optimizer.state[p]
                    target_dev = torch.device("cpu") if use_low_vram else p.device
                    target_dt = torch.float32 if use_low_vram else p.dtype
                    st["step"] = warm_step if (use_muon or use_low_vram) else torch.tensor(float(warm_step))
                    st["exp_avg"] = torch.zeros(p.shape, device=target_dev, dtype=target_dt)
                    st["exp_avg_sq"] = (warm_cache[pname].to(device=target_dev, dtype=target_dt) * corr).clone()
                    restored += 1
        warm_started = restored > 0

    if warm_started:
        warmup_steps = min(5, max(1, inner_steps // 16)) if inner_steps >= 16 else 0
    else:
        warmup_steps = min(10, max(1, inner_steps // 8)) if inner_steps >= 16 else 0

    var_env = os.getenv("SENECA_VARIABLE_LOOPS", "0").strip().lower()
    use_var_loops = (
        (var_env in ("1", "true", "yes") and bool(model.cfg.use_loop_film and model.cfg.max_loops > model.cfg.min_loops))
        if variable_loops is None
        else bool(variable_loops)
    )
    loop_rng = random.Random(2026 + inner_steps)

    start_step = 0
    tokens_done = 0
    loss_sum = 0.0
    saved_cursor: int | None = None
    if resume_path is not None and resume_path.is_file():
        snap = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if "start_state" in snap and isinstance(snap["start_state"], dict):
            start_state = {k: v.detach().float().cpu().clone() for k, v in snap["start_state"].items()}
        model.load_state_dict(snap["model"])
        optimizer.load_state_dict(snap["optimizer"])
        start_step = int(snap.get("step", 0))
        tokens_done = int(snap.get("tokens_done", 0))
        loss_sum = float(snap.get("loss_sum", 0.0))
        if "cursor" in snap and snap["cursor"] is not None:
            saved_cursor = int(snap["cursor"])
        if "loop_rng_state" in snap and snap["loop_rng_state"] is not None:
            try:
                loop_rng.setstate(snap["loop_rng_state"])
            except Exception:
                pass

    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(plan.dtype_name, torch.float32)
    use_amp = hw.backend in ("cuda", "rocm") and amp_dtype != torch.float32
    # Enable GradScaler for fp16 on CUDA/ROCm; bf16 and MPS/CPU fp32 run unscaled
    scaler = torch.amp.GradScaler("cuda", enabled=(hw.backend in ("cuda", "rocm") and amp_dtype == torch.float16))

    seq_len = min(plan.seq_len, model.cfg.context)
    n_tok = len(tokens)
    max_start_off = max(0, n_tok - seq_len - 1)
    start_off = max(0, min(int(subshard_offset_tokens or 0), max_start_off))
    if subshard_tokens is not None and int(subshard_tokens) > 0:
        end_off = min(n_tok, start_off + int(subshard_tokens) + 1)
        if end_off - start_off < seq_len + 1:
            end_off = n_tok
    else:
        end_off = n_tok
    if saved_cursor is not None and start_off <= saved_cursor < end_off:
        cursor = saved_cursor
    else:
        window_span = max(1, (end_off - start_off) - seq_len)
        cursor = start_off + ((start_step * eff_grad_accum * eff_micro_batch * seq_len) % window_span)

    # Pre-warm RoPE & SWA caches on device before optional torch.compile (prevents graph breaks)
    model._get_rope(seq_len, device)
    model._get_swa_mask(seq_len, device)

    compile_env = os.getenv("SENECA_COMPILE", "auto").strip().lower()
    # Block-Diffusion already compiles its own Triton FlexAttention kernel inside models.py;
    # wrapping full blocks in blk.compile() + checkpoint(BlockMask) causes multi-minute Inductor hangs.
    use_compile = (
        hasattr(torch, "compile")
        and os.name != "nt"
        and not is_bd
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
            cc_major = 0
            if device.type == "cuda" and torch.cuda.is_available():
                try:
                    cc_major = int(torch.cuda.get_device_capability(device)[0])
                except Exception:
                    cc_major = 0
            for blk in list(model.entry_blocks) + list(model.core_blocks) + list(model.exit_blocks):
                # Only skip full DeltaNet block compile on Blackwell (sm_100+/sm_120+ on PyTorch 2.7),
                # where Inductor hangs unrolling the 64-chunk loop. Ampere/Ada/Hopper (3090/4090/A100/H100)
                # compile GatedDeltaNetAttention cleanly for ~2x speedup (~9.5k vs ~5k tok/s)!
                if (getattr(blk, "use_deltanet", False) or hasattr(blk, "deltanet")) and cc_major >= 10:
                    if hasattr(blk, "mlp") and hasattr(blk.mlp, "compile"):
                        blk.mlp.compile()
                else:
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
    tokens_this_call = 0
    steps_done = start_step
    paused = False

    for step in range(start_step, inner_steps):
        if pause_check is not None and pause_check():
            paused = True
            if resume_path is not None:
                resume_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "start_state": start_state,
                        "step": step,
                        "tokens_done": tokens_done,
                        "loss_sum": loss_sum,
                        "cursor": cursor,
                        "loop_rng_state": loop_rng.getstate(),
                    },
                    str(resume_path),
                )
            break

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_loops = model.sample_train_loops(loop_rng, max_loops_cap=max_loops_cap) if use_var_loops else model.cfg.n_loops
        step_tokens = 0
        for _micro_idx in range(eff_grad_accum):
            xs, ys = [], []
            for _b in range(eff_micro_batch):
                if cursor + seq_len + 1 > end_off:
                    if end_off - start_off >= seq_len + 1 and cursor < end_off:
                        # Last sequence in an EOF-aligned shard slice: shift left by up to 1 sequence to hit exact end
                        chunk_start = end_off - seq_len - 1
                        cursor = start_off
                    else:
                        cursor = start_off
                        chunk_start = cursor
                        cursor += seq_len
                else:
                    chunk_start = cursor
                    cursor += seq_len
                chunk = tokens[chunk_start : chunk_start + seq_len + 1].astype(np.int64)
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
                    loss_scaled = loss / eff_grad_accum
            else:
                _, loss = forward_model(
                    x_t, y_t, n_loops=step_loops, deep_supervision=False, run_mtp=True, return_logits=False
                )
                loss_scaled = loss / eff_grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            step_loss += float(loss.detach().item()) / eff_grad_accum
            step_tokens += int(x_t.numel())

        # Short cold-start linear inner warmup prevents uncalibrated AdamW/Muon variance spikes on Steps 1..10
        if warmup_steps > 0:
            lr_mult = (0.15 + 0.85 * ((step + 1) / warmup_steps)) if step < warmup_steps else 1.0
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * lr_mult

        if use_low_vram:
            optimizer.clip_grad_norm_(1.0)
            optimizer.step()
        elif scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        tokens_done += step_tokens
        tokens_this_call += step_tokens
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
            cur_tps = tokens_this_call / max(1e-3, time.perf_counter() - t0)
        if heartbeat_cb is not None and (steps_done == 1 or steps_done % 10 == 0 or steps_done == inner_steps):
            heartbeat_cb(steps_done, step_loss, cur_tps)

    if not paused and resume_path is not None and resume_path.is_file():
        resume_path.unlink(missing_ok=True)

    # Persist unbiased AdamW second-moment (`exp_avg_sq`) on CPU for next round's warm-start
    if not paused and (steps_done - start_step) >= 10:
        try:
            param_by_id = {id(p): name for name, p in model.named_parameters()}
            new_warm: dict[str, torch.Tensor] = {}
            for group in optimizer.param_groups:
                if group.get("use_muon", False):
                    continue
                b2 = float(group.get("betas", (0.9, 0.95))[1])
                for p in group["params"]:
                    st = optimizer.state.get(p)
                    if not st or "exp_avg_sq" not in st:
                        continue
                    pname = param_by_id.get(id(p))
                    if not pname:
                        continue
                    raw_step = st.get("step", steps_done)
                    t_step = int(raw_step.item()) if isinstance(raw_step, torch.Tensor) else int(raw_step)
                    denom_corr = max(1e-6, 1.0 - (b2 ** max(1, t_step)))
                    new_warm[pname] = (st["exp_avg_sq"].detach().float().cpu() / denom_corr).clone()
            if new_warm:
                setattr(model, "_seneca_warm_exp_avg_sq", new_warm)
        except Exception:
            pass

    elapsed = max(1e-3, time.perf_counter() - t0)
    mean_loss = loss_sum / max(1, steps_done)
    tok_s = tokens_this_call / elapsed

    if isinstance(optimizer, CPUOffloadMuonAdamW):
        end_state = optimizer.export_fp32_state_dict()
        optimizer.remove_hooks()
    else:
        end_state = model.state_dict()
    delta = compute_delta(start_state, end_state)
    blob, sha256 = encode_delta_bytes(delta)
    return InnerTrainResult(
        delta_bytes=blob,
        delta_sha256=sha256,
        mean_loss=mean_loss,
        tokens_processed=tokens_done,
        tok_per_sec=tok_s,
        steps_completed=steps_done,
        paused=paused,
        optimizer_used=optimizer_used,
    )
