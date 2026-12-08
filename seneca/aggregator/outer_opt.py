"""FP32 Master Weights & DiLoCo Outer-Nesterov-SGD Optimizer with Safetensors Checkpointing."""
from __future__ import annotations

import hashlib
import math
from typing import Mapping

from safetensors.torch import load as st_load
from safetensors.torch import save as st_save
import torch


class OuterNesterovOptimizer:
    """Maintains FP32 master weights + Nesterov momentum buffers across DiLoCo rounds.

    DiLoCo outer step for pseudo-gradient g = theta_old - theta_worker:
        v_{t+1} = mu * v_t + g
        theta_{t+1} = theta_t - lr_outer * (mu * v_{t+1} + g)
    """

    def __init__(
        self,
        state_dict: Mapping[str, torch.Tensor],
        lr_outer: float = 0.7,
        momentum: float = 0.9,
    ):
        self.lr_outer = float(lr_outer)
        self.momentum = float(momentum)
        self.master_weights: dict[str, torch.Tensor] = {
            k: v.detach().float().cpu().clone() for k, v in state_dict.items()
        }
        self.velocity: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in self.master_weights.items()
        }

    def preview_step(
        self,
        pseudo_grad: Mapping[str, torch.Tensor],
        lr_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Returns candidate weights WITHOUT mutating master weights or velocity (used for Layer 4 Holdout Canary)."""
        lr = self.lr_outer * lr_scale
        mu = self.momentum
        out: dict[str, torch.Tensor] = {}
        for k, w in self.master_weights.items():
            g = pseudo_grad[k].detach().float().cpu()
            v_next = mu * self.velocity[k] + lr_scale * g
            out[k] = w - lr * (mu * v_next + g)
        return out

    def step(
        self,
        pseudo_grad: Mapping[str, torch.Tensor],
        lr_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Commits the Nesterov outer update to FP32 master weights & momentum state.

        Scales the velocity accumulation by `lr_scale` so damped line-search rounds
        never snowball stale momentum faster than master weights actually move.
        """
        lr = self.lr_outer * lr_scale
        mu = self.momentum
        for k, w in self.master_weights.items():
            g = pseudo_grad[k].detach().float().cpu()
            v_next = mu * self.velocity[k] + lr_scale * g
            self.velocity[k] = v_next
            self.master_weights[k] = w - lr * (mu * v_next + g)
        return self.master_weights

    def export_safetensors_bytes(self, dtype: torch.dtype = torch.bfloat16) -> tuple[bytes, str]:
        """Serializes master weights to compact safetensors bytes + SHA-256 hex digest."""
        tensors = {k: v.to(dtype).contiguous() for k, v in self.master_weights.items()}
        blob = st_save(tensors)
        return blob, hashlib.sha256(blob).hexdigest()

    @staticmethod
    def load_safetensors_bytes(blob: bytes) -> dict[str, torch.Tensor]:
        return {k: v.float().cpu() for k, v in st_load(blob).items()}


def evaluate_holdout_ppl(
    model: torch.nn.Module,
    candidate_weights: Mapping[str, torch.Tensor],
    holdout_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device = "cpu",
    eval_loops: int | None = None,
) -> float:
    """Computes perplexity on the aggregator's private holdout token batches.

    Uses native FP32 on CPU (much faster than emulated CPU BF16 on non-AVX512-BF16 CPUs)
    and BF16 autocast on CUDA/ROCm, with Chunked Cross-Entropy (`return_logits=False`).
    """
    import os

    orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    dev_str = str(device)
    use_cuda_bf16 = dev_str.startswith("cuda")
    if eval_loops is None:
        env_l = os.getenv("SENECA_EVAL_LOOPS", os.getenv("SENECA_MAX_TRAIN_LOOPS", "2")).strip()
        eval_loops = int(env_l) if env_l.isdigit() and int(env_l) >= 1 else None

    def _fwd(xb: torch.Tensor, yb: torch.Tensor):
        if eval_loops is not None:
            try:
                return model(xb, yb, n_loops=eval_loops, deep_supervision=False, run_mtp=False, return_logits=False)
            except TypeError:
                pass
        try:
            return model(xb, yb, deep_supervision=False, run_mtp=False, return_logits=False)
        except TypeError:
            try:
                return model(xb, yb, return_logits=False)
            except TypeError:
                return model(xb, yb)

    try:
        model.load_state_dict({k: v.to(device) for k, v in candidate_weights.items()}, strict=True)
        model.eval()
        total_loss = 0.0
        total_batches = 0
        with torch.no_grad():
            for x, y in holdout_batches:
                xb, yb = x.to(device), y.to(device)
                if use_cuda_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, loss = _fwd(xb, yb)
                else:
                    _, loss = _fwd(xb, yb)
                total_loss += float(loss.item())
                total_batches += 1
        mean_loss = total_loss / max(1, total_batches)
        return float(math.exp(min(20.0, mean_loss)))
    finally:
        model.load_state_dict({k: v.to(device) for k, v in orig_state.items()}, strict=True)
