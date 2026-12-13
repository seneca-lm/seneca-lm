"""RunManifest schema for model-agnostic SENECA campaigns (Pretraining DiLoCo & Verifiable GRPO)."""
from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, Field


class RunManifest(BaseModel):
    run_id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9_-]{2,48}$")
    title: str
    mode: Literal["pretrain_diloco", "grpo_rlvr"] = "pretrain_diloco"
    arch: str = "looped_v3_455m"
    tokenizer_sha256: str = ""
    dataset_name: str = "seneca-open-corpus-v1"
    target_tokens: int = 50_000_000_000
    # DiLoCo inner/outer hyperparameters
    optimizer: Literal["muon", "adamw", "auto"] = "muon"
    inner_steps: int = 250
    inner_lr: float = 3e-4
    inner_weight_decay: float = 0.05
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    effective_batch_tokens: int = 65_536
    # Global WSD LR schedule & Async Delayed-Nesterov / DyLU (arXiv:2401.09135)
    lr_schedule: Literal["constant", "wsd"] = "constant"
    lr_warmup_frac: float = 0.05
    lr_decay_frac: float = 0.20
    lr_min_ratio: float = 0.08
    delayed_nesterov_n: int = 1  # 1 = standard Nesterov; >1 (e.g. 4) = Delayed Nesterov (c=0)
    dylu_enabled: bool = True
    canary_path: str = ""  # optional per-run holdout canary .bin override
    # Semi-async round & Byzantine policy
    round_quorum: int = 8
    max_staleness: int = 3
    lease_ttl_sec: int = 5400
    heartbeat_timeout_sec: int = 900
    cosine_min_sim: float = 0.05
    trim_ratio: float = 0.15
    max_norm_ratio: float = 3.0
    max_val_ppl_regression: float = 0.03  # max +3% PPL regression before bisection triggers

    def scheduled_inner_lr(self, global_tokens: int) -> float:
        """Computes global WSD (Warmup -> Stable -> Cosine Decay) inner LR across DiLoCo rounds."""
        base = float(self.inner_lr)
        if self.lr_schedule != "wsd" or self.target_tokens <= 0:
            return base
        progress = max(0.0, min(1.0, float(global_tokens) / float(self.target_tokens)))
        w = max(0.0, min(0.3, float(self.lr_warmup_frac)))
        d = max(0.0, min(0.5, float(self.lr_decay_frac)))
        min_lr = base * max(0.01, min(1.0, float(self.lr_min_ratio)))
        if w > 0.0 and progress < w:
            return min_lr + (base - min_lr) * (progress / w)
        decay_start = max(w, 1.0 - d)
        if d > 0.0 and progress >= decay_start:
            frac = min(1.0, (progress - decay_start) / max(1e-9, 1.0 - decay_start))
            return min_lr + 0.5 * (base - min_lr) * (1.0 + math.cos(math.pi * frac))
        return base
