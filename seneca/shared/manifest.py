"""RunManifest schema for model-agnostic SENECA campaigns (Pretraining DiLoCo & Verifiable GRPO)."""
from __future__ import annotations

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
    inner_steps: int = 250
    inner_lr: float = 3e-4
    inner_weight_decay: float = 0.05
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    effective_batch_tokens: int = 65_536
    # Semi-async round & Byzantine policy
    round_quorum: int = 8
    max_staleness: int = 3
    lease_ttl_sec: int = 5400
    heartbeat_timeout_sec: int = 900
    cosine_min_sim: float = 0.05
    trim_ratio: float = 0.15
    max_norm_ratio: float = 3.0
    max_val_ppl_regression: float = 0.03  # max +3% PPL regression before bisection triggers
