"""Shared checkpoint I/O, DDP, pause/resume, and ChatML/Thinking/Tool utilities for SENECA V4 post-training."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
import torch
import torch.distributed as dist

from seneca.shared.models import SenecaLoopedLM, build_model


def ensure_hf_cache() -> None:
    base = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "seneca-posttrain-hf")))
    for sub in ("hub", "datasets", "xet"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(base)
    os.environ["HF_HUB_CACHE"] = str(base / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(base / "datasets")


def init_ddp() -> tuple[bool, int, int, int, torch.device]:
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        try:
            dist.init_process_group(backend=backend, device_id=device if torch.cuda.is_available() else None)
        except TypeError:
            dist.init_process_group(backend=backend)
        return True, dist.get_rank(), dist.get_world_size(), local_rank, device
    return False, 0, 1, 0, device


def cleanup_ddp(ddp: bool) -> None:
    if ddp and dist.is_initialized():
        dist.destroy_process_group()


def load_v4_checkpoint(
    ckpt_path: Path,
    arch: str = "looped_v4_450m",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SenecaLoopedLM:
    """Loads any SENECA V4 checkpoint (.safetensors or .pt) cleanly into SenecaLoopedLM."""
    ckpt_path = Path(ckpt_path)
    if ckpt_path.is_dir():
        for name in ("model.safetensors", "final.safetensors", "final.pt"):
            if (ckpt_path / name).is_file():
                ckpt_path = ckpt_path / name
                break
    model = build_model(arch)
    if ckpt_path.suffix == ".safetensors":
        sd = st_load_file(str(ckpt_path), device="cpu")
    else:
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    cleaned = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(cleaned, strict=True)
    return model.to(device=device, dtype=dtype)


def save_v4_checkpoint(
    model: SenecaLoopedLM,
    out_dir: Path,
    meta: dict[str, Any] | None = None,
    filename: str = "model.safetensors",
) -> Path:
    """Atomically exports a SENECA V4 checkpoint as BF16 .safetensors + config.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in raw.state_dict().items()}
    target = out_dir / filename
    tmp = target.with_suffix(".safetensors.tmp")
    st_save_file(sd, str(tmp))
    os.replace(tmp, target)
    cfg_doc = {
        "model_type": "seneca_looped_v4",
        "arch": raw.cfg.name,
        "vocab_size": raw.cfg.vocab_size,
        "d_model": raw.cfg.d_model,
        "n_loops": raw.cfg.n_loops,
        "context": raw.cfg.context,
        "params": sum(v.numel() for v in sd.values()),
        **(meta or {}),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
    return target


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int = 0) -> float:
    if warmup > 0 and step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    prog = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))


def load_token_shards(shard_dir: Path) -> list[np.ndarray]:
    """Memory-maps all uint16 .bin token shards in shard_dir (e.g. data_v4/anneal/)."""
    if not shard_dir or not shard_dir.exists():
        return []
    bins = sorted(shard_dir.glob("*.bin"))
    return [np.memmap(str(p), dtype=np.uint16, mode="r") for p in bins if p.stat().st_size > 16384]


def sample_replay_batch(
    shards: list[np.ndarray],
    batch_size: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _ in range(batch_size):
        mm = shards[rng.randrange(len(shards))]
        pos = rng.randrange(0, max(1, len(mm) - seq_len - 2))
        chunk = np.asarray(mm[pos : pos + seq_len + 1], dtype=np.int64)
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return (
        torch.from_numpy(np.stack(xs)).to(device, non_blocking=True),
        torch.from_numpy(np.stack(ys)).to(device, non_blocking=True),
    )


@torch.no_grad()
def evaluate_ppl_shards(
    model: SenecaLoopedLM,
    shards: list[np.ndarray],
    seq_len: int,
    device: torch.device,
    batches: int = 24,
    batch_size: int = 2,
) -> tuple[float, float]:
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    prev_gc = raw.grad_checkpointing
    raw.grad_checkpointing = False
    rng = random.Random(2026)
    loss_sum = 0.0
    use_amp = device.type == "cuda"
    for _ in range(batches):
        x, y = sample_replay_batch(shards, batch_size, seq_len, rng, device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = raw(x, y, deep_supervision=False, run_mtp=False, return_logits=False)
        else:
            _, loss = raw(x, y, deep_supervision=False, run_mtp=False, return_logits=False)
        loss_sum += float(loss.item())
    raw.grad_checkpointing = prev_gc
    raw.train()
    mean_l = loss_sum / max(1, batches)
    return mean_l, math.exp(min(20.0, mean_l))


def format_chat_turns(system: str, turns: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Standard SENECA V4 ChatML turn formatting (consistent across SFT, SimPO, GRPO, and Inference)."""
    out = [("system", f"<|system|>\n{system.strip()}\n<|end|>\n")]
    for role, text in turns:
        tag = "<|user|>" if role == "user" else "<|assistant|>"
        out.append((role, f"{tag}\n{text.strip()}\n<|end|>\n"))
    return out
