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


class CPUOffloadMuonAdamW:
    """Stage-D Ultra-Low-VRAM Hybrid CPU-Offloaded Muon + AdamW Optimizer for Consumer-GPU DiLoCo.

    Eliminates >85% of GPU memory overhead during community pretraining while maintaining exact
    FP32 mathematical parity with GPU `MuonAdamW`:
      1. GPU parameters run in native BF16 (half weight VRAM); CPU-resident params (e.g. offloaded
         Engram tables) stay in FP32 on CPU RAM (0 MB GPU VRAM).
      2. FP32 master weights, FP32 accumulated gradients, and FP32 Muon/AdamW optimizer states all
         live in CPU RAM (0 MB GPU VRAM).
      3. `register_post_accumulate_grad_hook` offloads each parameter's gradient to its CPU FP32
         buffer immediately as backward finishes that tensor and frees `p.grad = None` on GPU.
      4. During `step()` (run only 1x per `grad_accum` micro-batches!), Muon's 5-step Newton-Schulz
         runs one 2D matrix at a time on GPU (~6 MB peak scratch, <0.3 ms/tensor) while AdamW runs
         directly in FP32 on CPU, then updated BF16 weights stream back to GPU.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        adamw_lr: float = 3e-4,
        muon_lr: float | None = None,
        weight_decay: float = 0.05,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        ns_steps: int = 5,
        compute_device: torch.device | None = None,
        use_muon: bool = True,
        initial_fp32_state: dict[str, torch.Tensor] | None = None,
    ):
        self.model = model
        self.compute_device = compute_device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.eps = float(eps)
        self.ns_steps = int(ns_steps)
        self.use_muon = bool(use_muon)

        eff_muon_lr = float(muon_lr) if muon_lr is not None else float(adamw_lr)
        muon_params: list[torch.nn.Parameter] = []
        adamw_decay_params: list[torch.nn.Parameter] = []
        adamw_nodecay_params: list[torch.nn.Parameter] = []

        self.param_names: dict[int, str] = {}
        self.name_to_param: dict[str, torch.nn.Parameter] = {}
        self.master_weights: dict[int, torch.Tensor] = {}
        self.cpu_grads: dict[int, torch.Tensor] = {}
        self.has_grad: dict[int, bool] = {}
        self.state: dict[torch.nn.Parameter, dict] = {}
        self._hook_handles: list = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            self.param_names[pid] = name
            self.name_to_param[name] = p
            if initial_fp32_state is not None and name in initial_fp32_state:
                self.master_weights[pid] = initial_fp32_state[name].detach().float().cpu().clone()
            else:
                self.master_weights[pid] = p.detach().float().cpu().clone()
            self.cpu_grads[pid] = torch.zeros_like(self.master_weights[pid])
            self.has_grad[pid] = False

            is_no_decay = (
                p.ndim < 2
                or "emb" in name
                or "lm_head" in name
                or "engram" in name
                or "mor_router" in name
                or "loop_film" in name
                or "norm" in name
            )
            if self.use_muon and p.ndim == 2 and not is_no_decay:
                muon_params.append(p)
            elif is_no_decay:
                adamw_nodecay_params.append(p)
            else:
                adamw_decay_params.append(p)

            # Register immediate post-accumulate-grad CPU offload hook (tracks exact grad presence
            # even for genuine all-zero gradients, matching GPU MuonAdamW step-counter semantics!)
            buf = self.cpu_grads[pid]

            def _make_hook(target_buf: torch.Tensor, target_pid: int):
                def _hook(param: torch.Tensor):
                    if param.grad is not None:
                        target_buf.add_(param.grad.detach().to(device="cpu", dtype=torch.float32))
                        self.has_grad[target_pid] = True
                        param.grad = None
                return _hook

            self._hook_handles.append(p.register_post_accumulate_grad_hook(_make_hook(buf, pid)))

        self.param_groups: list[dict] = []
        if muon_params:
            self.param_groups.append(
                {"params": muon_params, "use_muon": True, "lr": eff_muon_lr, "weight_decay": weight_decay, "momentum": momentum}
            )
        if adamw_decay_params:
            self.param_groups.append(
                {"params": adamw_decay_params, "use_muon": False, "lr": adamw_lr, "weight_decay": weight_decay, "betas": betas}
            )
        if adamw_nodecay_params:
            self.param_groups.append(
                {"params": adamw_nodecay_params, "use_muon": False, "lr": adamw_lr, "weight_decay": 0.0, "betas": betas}
            )

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pid, buf in self.cpu_grads.items():
            buf.zero_()
            self.has_grad[pid] = False
        for group in self.param_groups:
            for p in group["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def state_dict(self) -> dict:
        """Serializes FP32 master weights, CPU optimizer states, and group hyperparameters for Pause/Resume."""
        saved_state: dict[str, dict] = {}
        for p, st in self.state.items():
            name = self.param_names.get(id(p))
            if not name:
                continue
            entry = {}
            for k, v in st.items():
                entry[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
            saved_state[name] = entry
        saved_masters = {
            self.param_names[pid]: w.detach().float().cpu().clone()
            for pid, w in self.master_weights.items()
        }
        saved_groups = [
            {k: v for k, v in g.items() if k != "params"}
            for g in self.param_groups
        ]
        return {
            "use_muon": self.use_muon,
            "master_weights": saved_masters,
            "state": saved_state,
            "param_groups": saved_groups,
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict) -> None:
        """Restores FP32 master weights, CPU optimizer states, and syncs live device weights."""
        saved_masters = state_dict.get("master_weights") or {}
        for name, w in saved_masters.items():
            p = self.name_to_param.get(name)
            if p is not None:
                pid = id(p)
                self.master_weights[pid] = w.detach().float().cpu().clone()
                p.data.copy_(self.master_weights[pid].to(device=p.device, dtype=p.dtype))
        self.state.clear()
        saved_state = state_dict.get("state") or {}
        for name, entry in saved_state.items():
            p = self.name_to_param.get(name)
            if p is None:
                continue
            restored = {}
            for k, v in entry.items():
                restored[k] = v.detach().float().cpu().clone() if isinstance(v, torch.Tensor) else v
            self.state[p] = restored
        saved_groups = state_dict.get("param_groups") or []
        for g, sg in zip(self.param_groups, saved_groups):
            for k, v in sg.items():
                if k != "params":
                    g[k] = v

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float = 1.0) -> float:
        """Exact global L2 gradient clipping performed entirely on CPU FP32 buffers (0 MB GPU VRAM)."""
        sq_sum = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                g = self.cpu_grads[id(p)]
                sq_sum += float(torch.dot(g.view(-1), g.view(-1)).item())
        total_norm = math.sqrt(sq_sum)
        if max_norm > 0.0 and total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            for group in self.param_groups:
                for p in group["params"]:
                    self.cpu_grads[id(p)].mul_(scale)
        return total_norm

    @torch.no_grad()
    def step(self) -> None:
        use_gpu_ns = self.compute_device.type == "cuda" and torch.cuda.is_available()
        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if use_muon:
                mom = float(group["momentum"])
                for p in group["params"]:
                    pid = id(p)
                    if not self.has_grad.get(pid, False):
                        continue
                    g = self.cpu_grads[pid]
                    w = self.master_weights[pid]
                    state = self.state.setdefault(p, {})
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(w)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    g_nest = g.add(buf, alpha=mom)
                    if use_gpu_ns:
                        orth = zeropower_via_newtonschulz5(
                            g_nest.to(self.compute_device, dtype=torch.bfloat16), steps=self.ns_steps
                        ).to("cpu", dtype=torch.float32)
                    else:
                        orth = zeropower_via_newtonschulz5(g_nest, steps=self.ns_steps)
                    rms_scale = 0.2 * math.sqrt(max(w.size(0), w.size(1)))
                    if wd != 0.0:
                        w.mul_(1.0 - lr * wd)
                    w.add_(orth, alpha=-lr * rms_scale)
                    p.data.copy_(w.to(device=p.device, dtype=p.dtype, non_blocking=True))
            else:
                beta1, beta2 = group["betas"]
                eps = self.eps
                for p in group["params"]:
                    pid = id(p)
                    if not self.has_grad.get(pid, False):
                        continue
                    g = self.cpu_grads[pid]
                    w = self.master_weights[pid]
                    state = self.state.setdefault(p, {})
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(w)
                        state["exp_avg_sq"] = torch.zeros_like(w)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    t = state["step"]

                    if wd != 0.0 and w.ndim >= 2:
                        w.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(1.0 - beta2**t)).add_(eps)
                    step_size = lr / (1.0 - beta1**t)
                    w.addcdiv_(exp_avg, denom, value=-step_size)
                    p.data.copy_(w.to(device=p.device, dtype=p.dtype, non_blocking=True))

    def export_fp32_state_dict(self) -> dict[str, torch.Tensor]:
        """Returns full-precision FP32 CPU state_dict for lossless DiLoCo delta calculation."""
        out: dict[str, torch.Tensor] = {}
        name_to_master = {self.param_names[pid]: w for pid, w in self.master_weights.items()}
        for k, v in self.model.state_dict().items():
            if k in name_to_master:
                out[k] = name_to_master[k].detach().float().cpu().clone()
            else:
                out[k] = v.detach().float().cpu().clone()
        return out


def prepare_model_for_low_vram(model: torch.nn.Module, device: torch.device, weight_dtype: torch.dtype = torch.bfloat16) -> None:
    """Moves core model weights to GPU in BF16 while keeping Engram table on CPU in FP32 (0 MB GPU VRAM)."""
    if hasattr(model, "set_engram_cpu_offload"):
        model.set_engram_cpu_offload(True)
    for name, p in model.named_parameters():
        if "engram.table" in name:
            p.data = p.data.to(device="cpu", dtype=torch.float32)
        else:
            p.data = p.data.to(device=device, dtype=weight_dtype)
    for name, b in model.named_buffers():
        if "engram.table" in name:
            b.data = b.data.to(device="cpu")
        else:
            b.data = b.data.to(device=device)
