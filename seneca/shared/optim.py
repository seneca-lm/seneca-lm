"""Pure-PyTorch Muon + AdamW Hybrid Optimizer for LoopedLM v4 (`SENECA-mini-preview`).

Applies Newton-Schulz orthogonalized momentum (Muon) to hidden 2D linear projection matrices
(QKV, O, SwiGLU gate/up/down) and decoupled AdamW to embeddings, RMSNorms, loop parameters,
and FiLM scales. Works natively on NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, and CPU with
zero extra dependencies and full `state_dict()` pause/resume snapshot support.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating the nearest semi-orthogonal matrix."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use bfloat16 on CUDA/ROCm for speed, float32 on CPU/MPS for numerical stability
    work_dtype = torch.bfloat16 if g.device.type == "cuda" else torch.float32
    x = g.to(work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonAdamW(Optimizer):
    """Single torch.optim.Optimizer combining Muon (2D hidden matrices) and AdamW (all other params)."""

    def __init__(
        self,
        param_groups: Iterable[dict],
        muon_lr: float = 0.015,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        ns_steps: int = 5,
    ):
        defaults = dict(
            use_muon=False,
            lr=adamw_lr,
            muon_lr=muon_lr,
            momentum=momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if use_muon:
                mom = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    # Nesterov-style lookahead before orthogonalization
                    g_nest = g.add(buf, alpha=mom)
                    orth = zeropower_via_newtonschulz5(g_nest, steps=ns_steps)
                    # RMS-matched scaling across rectangular weight shapes (Moonlight / Muon v2)
                    rms_scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    t = state["step"]

                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(1.0 - beta2**t)).add_(eps)
                    step_size = lr / (1.0 - beta1**t)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_muon_adamw(
    model: torch.nn.Module,
    adamw_lr: float = 3e-4,
    muon_lr: float | None = None,
    weight_decay: float = 0.05,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
) -> MuonAdamW:
    """Splits model parameters into Muon (2D block matrices) and AdamW (embeddings, norms, FiLM, scalars).

    Embeddings (`emb`, `lm_head`, `loop_emb`), FiLM scales, norms, and 1D scalars always get
    `weight_decay=0.0` so rare-token embeddings never shrink toward zero between DiLoCo rounds.
    """
    muon_params: list[torch.nn.Parameter] = []
    adamw_decay_params: list[torch.nn.Parameter] = []
    adamw_nodecay_params: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim < 2
            or "emb" in name
            or "lm_head" in name
            or "engram" in name
            or "mor_router" in name
            or "loop_film" in name
            or "norm" in name
        )
        if p.ndim == 2 and not is_no_decay:
            muon_params.append(p)
        elif is_no_decay:
            adamw_nodecay_params.append(p)
        else:
            adamw_decay_params.append(p)

    # Moonlight / Muon v2 applies `0.2 * sqrt(max(A, B))` inside step(), which ALREADY matches
    # AdamW's RMS update scale — so default muon_lr MUST equal adamw_lr (1x, NOT 15x!).
    eff_muon_lr = float(muon_lr) if muon_lr is not None else float(adamw_lr)
    groups = []
    if muon_params:
        groups.append({"params": muon_params, "use_muon": True, "lr": eff_muon_lr, "weight_decay": weight_decay, "momentum": momentum})
    if adamw_decay_params:
        groups.append({"params": adamw_decay_params, "use_muon": False, "lr": adamw_lr, "weight_decay": weight_decay, "betas": betas})
    if adamw_nodecay_params:
        groups.append({"params": adamw_nodecay_params, "use_muon": False, "lr": adamw_lr, "weight_decay": 0.0, "betas": betas})
    return MuonAdamW(groups, muon_lr=eff_muon_lr, adamw_lr=adamw_lr, momentum=momentum, betas=betas, weight_decay=weight_decay)
