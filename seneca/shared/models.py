"""Model-agnostic LoopedLM architecture registry for SENECA.

Supports:
  - looped_tiny          (~0.8M params) — fast CPU/GPU unit testing & Byzantine simulations
  - looped_v4_tiny       (~0.9M params) — fast unit testing with ALL v4 features enabled
  - looped_v3_455m       (452M unique, 22 phys -> 36 eff. layers at 2x loops) — v3 showcase
  - looped_v4_450m       (452.5M unique, 22 phys -> 22-78 eff. layers, 1x-5x loops) — SENECA-mini-preview
  - seneca_mini_preview  (alias for looped_v4_450m)
  - seneca_1b            (~1.12B unique, 28 phys -> 28-100 eff. layers, 1x-5x loops) — 1B+ flagship

LoopedLM v4 (`SENECA-mini-preview`) Innovations:
  1. Pure Dense recursive weights (zero external lookup tables; clean DiLoCo Int8+Zstd compression)
  2. Per-Loop AdaRMSNorm (multiplicative FiLM scale modulation per core block & loop pass,
     zero-initialized for stable Step-0 start and mathematically foldable for GGUF unrolling)
  3. Value-Residuals (ResFormer): gated skip of Layer-0 KV values (`v0`) into deeper blocks
  4. Hybrid Sliding-Window Attention (SWA, window=2048) + Global Full Attention every 4th block
     for low-VRAM 4k -> 16k RoPE context extension (`extend_context(16384, 500000.0)`)
  5. Adaptive 1x-5x loop depth with Deep Supervision for test-time compute scaling
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import os
import random
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")
try:
    _TORCH_VER = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
except Exception:
    _TORCH_VER = (2, 0)
_SDPA_HAS_GQA = _TORCH_VER >= (2, 5)
try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _create_block_mask,
        flex_attention as _raw_flex_attention,
    )
    _HAS_FLEX_ATTN = True
except Exception:
    _create_block_mask = None
    _raw_flex_attention = None
    _HAS_FLEX_ATTN = False
_COMPILED_FLEX_ATTN = None
_FLEX_ATTN_FAILED = False
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gated_delta_rule
    _HAS_FLA_DELTANET = True
except Exception:
    _fla_chunk_gated_delta_rule = None
    _HAS_FLA_DELTANET = False
_FLA_DELTANET_FAILED = False
_FLA_DELTANET_CHECKED = False


def _fla_device_supported(device: torch.device) -> bool:
    """Guard against C++ MLIR aborts in older Triton on NVIDIA Blackwell (sm_100/sm_120)."""
    global _FLA_DELTANET_CHECKED, _FLA_DELTANET_FAILED
    if _FLA_DELTANET_CHECKED:
        return not _FLA_DELTANET_FAILED
    _FLA_DELTANET_CHECKED = True
    try:
        if device.type != "cuda":
            _FLA_DELTANET_FAILED = True
            return False
        if getattr(torch.version, "hip", None) is None:
            major, _ = torch.cuda.get_device_capability(device)
            if major >= 10:
                import triton
                parts = []
                for p in triton.__version__.split("+")[0].split(".")[:3]:
                    digits = "".join(ch for ch in p if ch.isdigit())
                    parts.append(int(digits) if digits else 0)
                while len(parts) < 3:
                    parts.append(0)
                if tuple(parts) < (3, 7, 1):
                    _FLA_DELTANET_FAILED = True
                    return False
    except Exception:
        _FLA_DELTANET_FAILED = True
        return False
    return True


@torch.compiler.disable
def _run_fla_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor | None:
    """Fused Triton Gated DeltaNet kernel (cosine=0.99998 parity with WY solve; ~2.5-3x full-model speedup on ROCm/CUDA)."""
    global _FLA_DELTANET_FAILED
    if not _HAS_FLA_DELTANET or _FLA_DELTANET_FAILED or not _fla_device_supported(q.device):
        return None
    try:
        out, _ = _fla_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, scale=1.0)
        return out
    except Exception:
        _FLA_DELTANET_FAILED = True
        return None


@dataclass
class LoopedLMConfig:
    arch: str = "looped_v4_450m"
    vocab_size: int = 49152
    d_model: int = 1280
    n_heads: int = 20
    n_kv_heads: int = 4
    d_ff: int = 3584
    n_entry: int = 4
    n_core: int = 14
    n_exit: int = 4
    min_loops: int = 1
    n_loops: int = 2
    max_loops: int = 5
    context: int = 4096
    max_context: int = 16384
    rope_base: float = 50000.0
    rope_scale: float = 1.0
    z_loss_weight: float = 1e-4
    # LoopedLM v4 architectural toggles
    use_loop_film: bool = False
    use_value_residual: bool = False
    swa_window: int = 0  # 0 = full causal attention everywhere; >0 = hybrid SWA on core layers
    swa_full_every: int = 4  # Every Nth core block remains full global attention
    deep_supervision_weight: float = 0.0  # >0 adds auxiliary CE on penultimate loop state
    mtp_weight: float = 0.0  # >0 adds slim DeepSeek-style exit MTP head predicting t+2 (0% inference cost)
    # SENECA-X experimental toggles (all off by default -> 100% state_dict compatibility with v3/v4!)
    use_mor: bool = False  # Per-token Mixture-of-Recursions (adaptive 1..max_loops depth)
    mor_keep_ratios: tuple[float, ...] = (1.0, 0.75, 0.45, 0.20)
    mor_aux_weight: float = 0.01
    use_deltanet: bool = False  # 3:1 Gated DeltaNet fast-weight TTT linear memory inside core blocks
    deltanet_full_every: int = 4  # Every Nth core block stays Full Softmax Attention
    deltanet_chunk_size: int = 64
    engram_buckets: int = 0  # >0 adds compact gated 2+3-gram Engram lookup table (CPU-offloadable!)
    engram_dim: int = 512
    use_block_diffusion: bool = False  # Looped Block-Diffusion LM (BD3-LM style)
    diffusion_block_size: int = 16

    @property
    def physical_layers(self) -> int:
        return self.n_entry + self.n_core + self.n_exit

    @property
    def effective_layers(self) -> int:
        return self.n_entry + self.n_core * self.n_loops + self.n_exit

    @property
    def min_effective_layers(self) -> int:
        return self.n_entry + self.n_core * self.min_loops + self.n_exit

    @property
    def max_effective_layers(self) -> int:
        return self.n_entry + self.n_core * self.max_loops + self.n_exit

    def to_dict(self) -> dict:
        d = asdict(self)
        d["physical_layers"] = self.physical_layers
        d["effective_layers"] = self.effective_layers
        d["min_effective_layers"] = self.min_effective_layers
        d["max_effective_layers"] = self.max_effective_layers
        return d


_V4_MINI_CFG = LoopedLMConfig(
    arch="looped_v4_450m",
    vocab_size=49152,
    d_model=1280,
    n_heads=20,
    n_kv_heads=4,
    d_ff=3584,
    n_entry=4,
    n_core=14,
    n_exit=4,
    min_loops=1,
    n_loops=2,
    max_loops=5,
    context=4096,
    max_context=16384,
    rope_base=50000.0,
    rope_scale=1.0,
    z_loss_weight=1e-4,
    use_loop_film=True,
    use_value_residual=True,
    swa_window=2048,
    swa_full_every=4,
    deep_supervision_weight=0.15,
    mtp_weight=0.2,
)

MODEL_PRESETS: dict[str, LoopedLMConfig] = {
    "looped_tiny": LoopedLMConfig(
        arch="looped_tiny",
        vocab_size=256,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        n_entry=1,
        n_core=2,
        n_exit=1,
        min_loops=1,
        n_loops=2,
        max_loops=4,
        context=128,
        max_context=512,
        rope_base=10000.0,
    ),
    "looped_v4_tiny": LoopedLMConfig(
        arch="looped_v4_tiny",
        vocab_size=256,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        n_entry=1,
        n_core=4,
        n_exit=1,
        min_loops=1,
        n_loops=2,
        max_loops=5,
        context=64,
        max_context=256,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        swa_window=32,
        swa_full_every=2,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
    ),
    "looped_v3_455m": LoopedLMConfig(
        arch="looped_v3_455m",
        vocab_size=49152,
        d_model=1280,
        n_heads=20,
        n_kv_heads=4,
        d_ff=3584,
        n_entry=4,
        n_core=14,
        n_exit=4,
        min_loops=1,
        n_loops=2,
        max_loops=4,
        context=2048,
        max_context=4096,
        rope_base=50000.0,
    ),
    "looped_v4_450m": _V4_MINI_CFG,
    "seneca_mini_preview": _V4_MINI_CFG,
    # ------------------------------------------------------------------
    # SENECA-X Experimental Lab Presets (~125M class, native 4k context)
    # ------------------------------------------------------------------
    "seneca_x_e0_dense": LoopedLMConfig(
        arch="seneca_x_e0_dense",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=16,
        n_core=0,
        n_exit=0,
        min_loops=1,
        n_loops=1,
        max_loops=1,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_value_residual=True,
        mtp_weight=0.2,
    ),
    "seneca_x_e1_looped": LoopedLMConfig(
        arch="seneca_x_e1_looped",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=3,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
    ),
    "seneca_x_e2_mor": LoopedLMConfig(
        arch="seneca_x_e2_mor",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=4,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=True,
        mor_keep_ratios=(1.0, 0.75, 0.45, 0.20),
        mor_aux_weight=0.01,
    ),
    "seneca_x_e3_deltanet": LoopedLMConfig(
        arch="seneca_x_e3_deltanet",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=4,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=True,
        mor_keep_ratios=(1.0, 0.75, 0.45, 0.20),
        mor_aux_weight=0.01,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
    ),
    "seneca_x_e4_engram": LoopedLMConfig(
        arch="seneca_x_e4_engram",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=4,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=True,
        mor_keep_ratios=(1.0, 0.75, 0.45, 0.20),
        mor_aux_weight=0.01,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
        engram_buckets=65536,
        engram_dim=512,
    ),
    "seneca_x_e5_blockdiff": LoopedLMConfig(
        arch="seneca_x_e5_blockdiff",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=4,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.0,
        use_block_diffusion=True,
        diffusion_block_size=16,
    ),
    # Clean Peer-Reviewed SENECA-X V2 Ablation Series (E6-E9):
    # Strictly causal (prefix-invariance verified), fixed Engram init (non-zero proj + zero gate),
    # pure exp(CE) eval PPL, and matched outer DiLoCo round count!
    "seneca_x_e6_deltanet": LoopedLMConfig(
        arch="seneca_x_e6_deltanet",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=3,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=False,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
    ),
    "seneca_x_e7_engram": LoopedLMConfig(
        arch="seneca_x_e7_engram",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=3,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=False,
        use_deltanet=False,
        engram_buckets=65536,
        engram_dim=512,
    ),
    "seneca_x_e8_deltanet_engram": LoopedLMConfig(
        arch="seneca_x_e8_deltanet_engram",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=3,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=False,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
        engram_buckets=65536,
        engram_dim=512,
    ),
    "seneca_x_e9_causal_mor": LoopedLMConfig(
        arch="seneca_x_e9_causal_mor",
        vocab_size=49152,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=4,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=True,
        mor_keep_ratios=(1.0, 0.75, 0.45, 0.20),
        mor_aux_weight=0.01,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
        engram_buckets=65536,
        engram_dim=512,
    ),
    "seneca_x_e10_deltanet_127m": LoopedLMConfig(
        arch="seneca_x_e10_deltanet_127m",
        vocab_size=49152,
        d_model=896,
        n_heads=14,
        n_kv_heads=2,
        d_ff=2816,
        n_entry=2,
        n_core=4,
        n_exit=2,
        min_loops=1,
        n_loops=3,
        max_loops=4,
        context=4096,
        max_context=16384,
        rope_base=50000.0,
        use_loop_film=True,
        use_value_residual=True,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
        use_mor=False,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
    ),
    "seneca_1b": LoopedLMConfig(
        arch="seneca_1b",
        vocab_size=49152,
        d_model=1792,
        n_heads=28,
        n_kv_heads=7,
        d_ff=5120,
        n_entry=4,
        n_core=18,
        n_exit=6,
        min_loops=1,
        n_loops=3,
        max_loops=5,
        context=4096,
        max_context=16384,
        rope_base=100000.0,
        rope_scale=1.0,
        z_loss_weight=1e-4,
        use_loop_film=True,
        use_value_residual=True,
        swa_window=2048,
        swa_full_every=4,
        deep_supervision_weight=0.15,
        mtp_weight=0.2,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, scale_mod: torch.Tensor | None = None) -> torch.Tensor:
        w = self.weight if scale_mod is None else (self.weight * (1.0 + scale_mod))
        if _HAS_FUSED_RMS_NORM:
            return F.rms_norm(x, (x.shape[-1],), w.to(x.dtype), self.eps)
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * w.to(x.dtype)


def _ce_z_chunk(h_chunk: torch.Tensor, weight: torch.Tensor, t_chunk: torch.Tensor, z_weight: float) -> torch.Tensor:
    logits = F.linear(h_chunk, weight)
    loss = F.cross_entropy(logits, t_chunk, ignore_index=-100, reduction="sum")
    if z_weight > 0.0:
        valid = (t_chunk != -100).to(torch.float32)
        z = logits.logsumexp(dim=-1).float().pow(2)
        loss = loss + z_weight * (z * valid).sum()
    return loss


def chunked_cross_entropy(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    z_weight: float = 0.0,
    chunk_tokens: int = 1024,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Memory-efficient exact CE + z-loss over vocab without materializing a multi-GB full logits tensor."""
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)

    total = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        hc = h_flat[start:end]
        tc = t_flat[start:end]
        if use_checkpoint and h.requires_grad:
            c_loss = checkpoint(_ce_z_chunk, hc, weight, tc, z_weight, use_reentrant=False)
        else:
            c_loss = _ce_z_chunk(hc, weight, tc, z_weight)
        total = total + c_loss.float()
    return torch.where(valid_count > 0, total / denom, torch.zeros_like(total))


class ExitMTPHead(nn.Module):
    """Slim DeepSeek-V3-style exit Multi-Token Prediction (t+2) module.

    Fuses the final post-exit hidden state h_t with the next-token embedding e_{t+1}
    via a lightweight projection (~0.7% params, ~3-5% train FLOPs) and shares the tied
    LM head. Skipped during standard inference (0% cost) and safely droppable on GGUF export.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm_h = RMSNorm(d_model)
        self.norm_e = RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat((self.norm_h(h), self.norm_e(next_emb)), dim=-1)
        return self.out_norm(h + self.proj(fused))


def build_rope_tables(
    max_seq: int,
    head_dim: int,
    base: float = 50000.0,
    scale: float = 1.0,
    device: torch.device | None = None,
):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32, device=device) / max(1e-6, float(scale))
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    t = x.shape[2]
    if cos.shape[0] == x.shape[0] and cos.shape[2] == t:
        c = cos.to(x.dtype)
        s = sin.to(x.dtype)
    else:
        c = cos[:, :, pos_offset : pos_offset + t, :].to(x.dtype)
        s = sin[:, :, pos_offset : pos_offset + t, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


def build_swa_causal_mask(q_len: int, k_len: int, window: int, device: torch.device, pos_offset: int = 0) -> torch.Tensor:
    """Boolean causal sliding-window mask (`True` = attend) compatible with SDPA on CUDA/ROCm/MPS/CPU."""
    q_idx = torch.arange(pos_offset, pos_offset + q_len, device=device)[:, None]
    k_idx = torch.arange(0, k_len, device=device)[None, :]
    return (k_idx <= q_idx) & ((q_idx - k_idx) < window)


def build_block_diffusion_mask(seq_len: int, block_size: int, device: torch.device) -> torch.Tensor:
    """Exact BD3-LM attention mask for concatenated [x_noisy (T), x_clean (T)] sequence (shape 2T x 2T).

    - Clean tokens x_clean[block b] attend causally to x_clean[blocks 0..b] (standard causal KV-cache).
    - Noisy tokens x_noisy[block b] attend bidirectionally to x_noisy[block b] AND to x_clean[blocks 0..b-1].
    """
    idx = torch.arange(seq_len, device=device)
    blk = idx // block_size
    # Quadrants of (2T, 2T) boolean mask
    q_blk = blk[:, None]
    k_blk = blk[None, :]
    # Noisy queries (0..T-1): bidir within same noisy block + all strictly earlier clean blocks
    noisy_to_noisy = (q_blk == k_blk)
    noisy_to_clean = (k_blk < q_blk)
    # Clean queries (T..2T-1): standard causal over clean prefix (never see noisy)
    clean_to_noisy = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    clean_to_clean = (idx[None, :] <= idx[:, None])
    top = torch.cat((noisy_to_noisy, noisy_to_clean), dim=1)
    bot = torch.cat((clean_to_noisy, clean_to_clean), dim=1)
    return torch.cat((top, bot), dim=0)


def build_block_diffusion_noisy_mask(
    seq_len: int, block_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Memory-efficient float additive bias mask (1, 1, T, 2T) for the noisy stream only.

    Passing a float additive mask with expanded KV (enable_gqa=False) lets PyTorch dispatch to
    Memory-Efficient Attention (xFormers / AOTriton) in O(T) VRAM instead of falling back to
    O(T^2) MATH SDPA (which tries to allocate 12 GiB at T=4096).
    """
    idx = torch.arange(seq_len, device=device)
    blk = idx // block_size
    q_blk = blk[:, None]
    k_blk = blk[None, :]
    allow = torch.cat((q_blk == k_blk, k_blk < q_blk), dim=1)
    zero = torch.zeros((), device=device, dtype=dtype)
    neg_inf = torch.full((), float("-inf"), device=device, dtype=dtype)
    return torch.where(allow, zero, neg_inf)[None, None, :, :]


def build_block_diffusion_flex_mask(seq_len: int, block_size: int, device: torch.device):
    """Builds a sparse Triton FlexAttention BlockMask for the noisy stream (T x 2T).

    Returns None on CPU/MPS, older PyTorch, non-128-aligned lengths, or if disabled via env.
    """
    if (
        not _HAS_FLEX_ATTN
        or _FLEX_ATTN_FAILED
        or device.type != "cuda"
        or (seq_len % 128) != 0
        or os.getenv("SENECA_DISABLE_FLEX_ATTN", "0").strip().lower() in ("1", "true", "yes")
    ):
        return None
    t_len = int(seq_len)
    bsz = int(block_size)

    def _bd_noisy_mod(_b, _h, q_idx, kv_idx):
        q_blk = q_idx // bsz
        in_noisy = kv_idx < t_len
        same_noisy_blk = in_noisy & (q_blk == (kv_idx // bsz))
        earlier_clean_blk = (~in_noisy) & (((kv_idx - t_len) // bsz) < q_blk)
        return same_noisy_blk | earlier_clean_blk

    return _create_block_mask(_bd_noisy_mod, B=None, H=None, Q_LEN=t_len, KV_LEN=2 * t_len, device=device)


def _block_diffusion_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_rep: int,
    use_native_gqa: bool,
    bd_block_mask=None,
    bd_noisy_mask: torch.Tensor | None = None,
    bd_block_size: int = 16,
) -> torch.Tensor:
    """Exact split BD3-LM attention for concatenated [noisy (T) | clean (T)] streams.

    1) Clean queries attend ONLY causally to clean keys -> pure FlashAttention-2 (0 mask, 50% FLOPs).
    2) Noisy queries attend to [same noisy block | earlier clean blocks] -> FlexAttention (O(T) VRAM,
       skips masked tiles) with automatic Memory-Efficient Attention float-mask fallback.
    """
    global _COMPILED_FLEX_ATTN, _FLEX_ATTN_FAILED
    t_eff = q.shape[2] // 2
    q_noisy = q[:, :, :t_eff, :].contiguous()
    q_clean = q[:, :, t_eff:, :].contiguous()
    k_clean = k[:, :, t_eff:, :].contiguous()
    v_clean = v[:, :, t_eff:, :].contiguous()

    # 1. Clean stream: pure causal FlashAttention-2 (zero mask overhead!)
    if use_native_gqa:
        attn_c = F.scaled_dot_product_attention(q_clean, k_clean, v_clean, is_causal=True, enable_gqa=True)
    else:
        kc = k_clean.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_clean
        vc = v_clean.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_clean
        attn_c = F.scaled_dot_product_attention(q_clean, kc, vc, is_causal=True)

    # 2. Noisy stream: expand KV once so both FlexAttention & Efficient-SDPA avoid GQA-with-mask bugs
    k_full = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    v_full = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v

    attn_n = None
    if bd_block_mask is not None and _HAS_FLEX_ATTN and not _FLEX_ATTN_FAILED:
        try:
            is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
            if is_compiling:
                attn_n = _raw_flex_attention(q_noisy, k_full, v_full, block_mask=bd_block_mask)
            else:
                if _COMPILED_FLEX_ATTN is None:
                    _COMPILED_FLEX_ATTN = torch.compile(_raw_flex_attention)
                attn_n = _COMPILED_FLEX_ATTN(q_noisy, k_full, v_full, block_mask=bd_block_mask)
        except Exception:
            _FLEX_ATTN_FAILED = True
            attn_n = None

    if attn_n is None:
        n_mask = bd_noisy_mask
        if n_mask is None or n_mask.dtype != q_noisy.dtype or n_mask.device != q_noisy.device:
            n_mask = build_block_diffusion_noisy_mask(t_eff, bd_block_size, q_noisy.device, q_noisy.dtype)
        attn_n = F.scaled_dot_product_attention(q_noisy, k_full, v_full, attn_mask=n_mask, is_causal=False)

    return torch.cat((attn_n, attn_c), dim=2)


class GatedDeltaNetAttention(nn.Module):
    """Exact Chunkwise-Parallel Gated DeltaNet (Fast-Weight Online TTT Memory, Yang et al. / Qwen3.5).

    Per-head online delta-rule state update:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
        o_t = S_t^T q_t

    Uses exact chunkwise WY triangular solve (`torch.linalg.solve_triangular`) over chunks of C=64
    so it runs natively at high speed on ROCm, CUDA, MPS, and CPU with zero custom Triton kernels.
    """

    def __init__(self, cfg: LoopedLMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.chunk_size = max(16, int(cfg.deltanet_chunk_size))
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.alpha_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.beta_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.o_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Init forget gate near ~0.95 (long 4k memory retention) and online step beta near ~0.15
        nn.init.constant_(self.alpha_proj.bias, 2.8)
        nn.init.constant_(self.beta_proj.bias, -1.6)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, c = h.shape
        nh, hd = self.n_heads, self.head_dim
        orig_dtype = h.dtype

        # Fast fused Triton path via flash-linear-attention (exact parity: cos=0.999979, ~5.9 ms/layer @ B=4, 4k!)
        fla_dtype = (
            torch.get_autocast_dtype("cuda")
            if (h.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else orig_dtype
        )
        if (
            _HAS_FLA_DELTANET
            and not _FLA_DELTANET_FAILED
            and h.device.type == "cuda"
            and fla_dtype in (torch.bfloat16, torch.float16)
            and os.getenv("SENECA_DISABLE_FLA", "0").strip().lower() not in ("1", "true", "yes")
        ):
            q_f = F.normalize(self.q_proj(h).view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            k_f = F.normalize(self.k_proj(h).view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            v_f = self.v_proj(h).view(b, t, nh, hd).to(fla_dtype).contiguous()
            g_f = F.logsigmoid(self.alpha_proj(h).float()).clamp_min(-8.0).contiguous()
            beta_f = torch.sigmoid(self.beta_proj(h).float()).to(fla_dtype).contiguous()
            o_fla = _run_fla_gated_delta_rule(q_f, k_f, v_f, g_f, beta_f)
            if o_fla is not None:
                g_out_f = F.silu(self.g_proj(h).view(b, t, nh, hd))
                out_f = self.o_norm(o_fla.to(orig_dtype)) * g_out_f.to(orig_dtype)
                return self.proj(out_f.reshape(b, t, c))

        q = F.normalize(self.q_proj(h).view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h).view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(h).view(b, t, nh, hd).transpose(1, 2).float()
        g_out = F.silu(self.g_proj(h).view(b, t, nh, hd).transpose(1, 2))

        # Log-decay log(alpha_t) in (-inf, 0) and delta-rule learning rate beta_t in (0, 1)
        log_alpha = F.logsigmoid(self.alpha_proj(h).transpose(1, 2).float()).clamp_min(-8.0)  # (B, H, T)
        beta = torch.sigmoid(self.beta_proj(h).transpose(1, 2).float())  # (B, H, T)

        cs = min(self.chunk_size, t)
        pad = (cs - (t % cs)) % cs
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            beta = F.pad(beta, (0, pad))

        t_pad = q.shape[2]
        n_chunks = t_pad // cs
        q = q.view(b, nh, n_chunks, cs, hd)
        k = k.view(b, nh, n_chunks, cs, hd)
        v = v.view(b, nh, n_chunks, cs, hd)
        la = log_alpha.view(b, nh, n_chunks, cs)
        bt = beta.view(b, nh, n_chunks, cs)

        # Cumulative log-decay within each chunk: g_i = sum_{j=0..i} log(alpha_j)
        g_cum = la.cumsum(dim=-1)  # (B, H, N, C)
        g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(-20.0, 20.0)
        strict_lower = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=h.device), diagonal=-1)
        causal_mask = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=h.device), diagonal=0)
        decay_strict = torch.where(strict_lower, g_diff.exp(), torch.zeros_like(g_diff))
        decay_causal = torch.where(causal_mask, g_diff.exp(), torch.zeros_like(g_diff))

        # Exact WY system per chunk: (I + M) W = (beta * exp(g)) K,  (I + M) U = beta * V
        kk = torch.matmul(k, k.transpose(-1, -2))  # (B, H, N, C, C)
        eye = torch.eye(cs, device=h.device, dtype=torch.float32)
        a_mat = eye + bt.unsqueeze(-1) * decay_strict * kk

        rhs_w = (bt * g_cum.exp()).unsqueeze(-1) * k
        rhs_u = bt.unsqueeze(-1) * v
        # Batched unit-lower-triangular solve across all chunks simultaneously!
        w_all = torch.linalg.solve_triangular(a_mat, rhs_w, upper=False, unitriangular=True)
        u_all = torch.linalg.solve_triangular(a_mat, rhs_u, upper=False, unitriangular=True)

        # Intra-chunk QK^T attention matrix weighted by causal decay
        qk_causal = torch.matmul(q, k.transpose(-1, -2)) * decay_causal
        q_scaled = q * g_cum.exp().unsqueeze(-1)
        g_end = g_cum[..., -1:]  # (B, H, N, 1)
        k_decay_end = k * (g_end - g_cum).clamp(-20.0, 20.0).exp().unsqueeze(-1)
        chunk_decay = g_end.squeeze(-1).exp()  # (B, H, N)

        # Sequential recurrence across ONLY n_chunks (e.g. 64 chunks for 4k context!)
        state = torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
        outs = []
        for idx in range(n_chunks):
            u_adj = u_all[:, :, idx] - torch.matmul(w_all[:, :, idx], state)
            o_chunk = torch.matmul(q_scaled[:, :, idx], state) + torch.matmul(qk_causal[:, :, idx], u_adj)
            outs.append(o_chunk)
            state = state * chunk_decay[:, :, idx, None, None] + torch.matmul(
                k_decay_end[:, :, idx].transpose(-1, -2), u_adj
            )

        out = torch.cat(outs, dim=2)[:, :, :t, :]
        out = self.o_norm(out.to(orig_dtype)) * g_out.to(orig_dtype)
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, c))


class CompactEngramTable(nn.Module):
    """Lightweight gated 2-gram + 3-gram N-gram Engram lookup table (CPU-offloadable for 8GB VRAM!)."""

    def __init__(self, buckets: int, engram_dim: int, d_model: int):
        super().__init__()
        self.buckets = int(buckets)
        self.engram_dim = int(engram_dim)
        self.cpu_offload = False
        self.table = nn.Embedding(self.buckets, self.engram_dim)
        self.norm = RMSNorm(self.engram_dim)
        self.proj = nn.Linear(self.engram_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.table.weight, mean=0.0, std=0.01)
        # IMPORTANT: proj.weight MUST be non-zero while gate starts at 0.0!
        # Double-zero init (proj=0 AND gate=0) creates a dead saddle point where both gradients vanish identically.
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)

    def set_cpu_offload(self, enabled: bool) -> None:
        self.cpu_offload = bool(enabled)
        if self.cpu_offload:
            self.table.to("cpu")

    def forward(self, ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        # Causal 2-gram and 3-gram rolling hashes (zero future leakage; safe for all T >= 1!)
        ids_i64 = ids.to(torch.int64)
        prev1 = F.pad(ids_i64, (1, 0), value=0)[:, :-1]
        prev2 = F.pad(ids_i64, (2, 0), value=0)[:, :-2]
        h2 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761)) % self.buckets
        h3 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) % self.buckets

        if self.cpu_offload and self.table.weight.device.type == "cpu" and ids.device.type != "cpu":
            e = 0.5 * (self.table(h2.cpu()) + self.table(h3.cpu()))
            e = e.to(device=ids.device, dtype=target_dtype, non_blocking=True)
        else:
            if self.table.weight.device != ids.device:
                self.table.to(ids.device)
            e = 0.5 * (self.table(h2) + self.table(h3))
            e = e.to(target_dtype)
        return torch.tanh(self.gate).to(target_dtype) * self.proj(self.norm(e))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: LoopedLMConfig,
        is_core: bool = False,
        use_swa: bool = False,
        accept_value_residual: bool = False,
        use_deltanet: bool = False,
    ):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.swa_window = cfg.swa_window if use_swa else 0
        self.use_deltanet = bool(use_deltanet)

        self.norm1 = RMSNorm(cfg.d_model)
        if self.use_deltanet:
            self.deltanet = GatedDeltaNetAttention(cfg)
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
            self.proj = None
            self.q_norm = None
            self.k_norm = None
        else:
            self.deltanet = None
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
            self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(cfg.d_model)
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

        # V4 Feature 1: Per-Loop AdaRMSNorm multiplicative FiLM modulation (zero-init -> exact RMSNorm at Step 0)
        if is_core and cfg.use_loop_film:
            self.loop_film_attn = nn.Parameter(torch.zeros(cfg.max_loops, cfg.d_model))
            self.loop_film_mlp = nn.Parameter(torch.zeros(cfg.max_loops, cfg.d_model))
        else:
            self.register_parameter("loop_film_attn", None)
            self.register_parameter("loop_film_mlp", None)

        # V4 Feature 2: Value-Residual gate (ResFormer) bounded in [-0.5, 0.5], zero-init -> identity at Step 0
        if accept_value_residual and cfg.use_value_residual and not self.use_deltanet:
            self.v_res_weight = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("v_res_weight", None)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int = -1,
        v0: torch.Tensor | None = None,
        swa_mask: torch.Tensor | None = None,
        return_v: bool = False,
        bd_block_mask=None,
        bd_noisy_mask: torch.Tensor | None = None,
        bd_block_size: int = 0,
    ):
        b, t, c = x.shape
        s1 = self.loop_film_attn[loop_idx] if (self.loop_film_attn is not None and loop_idx >= 0) else None
        h = self.norm1(x, scale_mod=s1)

        if self.deltanet is not None:
            x = x + self.deltanet(h)
            v_raw = None
        else:
            q = self.q_norm(self.q_proj(h).view(b, t, self.n_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(h).view(b, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v_raw = self.v_proj(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

            v = v_raw
            if self.v_res_weight is not None and v0 is not None:
                g = (0.5 * torch.tanh(self.v_res_weight)).to(v.dtype)
                v = (1.0 - g) * v + g * v0.to(v.dtype)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            use_native_gqa = _SDPA_HAS_GQA and self.n_rep > 1
            if bd_block_size > 0:
                attn = _block_diffusion_sdpa(
                    q,
                    k,
                    v,
                    n_rep=self.n_rep,
                    use_native_gqa=use_native_gqa,
                    bd_block_mask=bd_block_mask,
                    bd_noisy_mask=bd_noisy_mask,
                    bd_block_size=bd_block_size,
                )
            else:
                if self.n_rep > 1 and not use_native_gqa:
                    k = k.repeat_interleave(self.n_rep, dim=1)
                    v_attn = v.repeat_interleave(self.n_rep, dim=1)
                else:
                    v_attn = v

                if swa_mask is not None:
                    mask = swa_mask
                    if use_native_gqa:
                        attn = F.scaled_dot_product_attention(q, k, v_attn, attn_mask=mask, is_causal=False, enable_gqa=True)
                    else:
                        attn = F.scaled_dot_product_attention(q, k, v_attn, attn_mask=mask, is_causal=False)
                elif self.swa_window > 0 and t > self.swa_window:
                    mask = build_swa_causal_mask(t, t, self.swa_window, x.device)
                    if use_native_gqa:
                        attn = F.scaled_dot_product_attention(q, k, v_attn, attn_mask=mask, is_causal=False, enable_gqa=True)
                    else:
                        attn = F.scaled_dot_product_attention(q, k, v_attn, attn_mask=mask, is_causal=False)
                else:
                    if use_native_gqa:
                        attn = F.scaled_dot_product_attention(q, k, v_attn, is_causal=True, enable_gqa=True)
                    else:
                        attn = F.scaled_dot_product_attention(q, k, v_attn, is_causal=True)

            x = x + self.proj(attn.transpose(1, 2).contiguous().view(b, t, c))

        s2 = self.loop_film_mlp[loop_idx] if (self.loop_film_mlp is not None and loop_idx >= 0) else None
        h2 = self.norm2(x, scale_mod=s2)
        x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
        if return_v:
            return x, v_raw
        return x


class SenecaLoopedLM(nn.Module):
    """Pure-weights recursive Looped Transformer (v3 & v4 SENECA-mini-preview) compatible with DiLoCo & GRPO."""

    def __init__(self, cfg: LoopedLMConfig):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpointing: bool | str = False
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.entry_blocks = nn.ModuleList(
            TransformerBlock(cfg, is_core=False, use_swa=False, accept_value_residual=(i > 0))
            for i in range(cfg.n_entry)
        )
        self.core_blocks = nn.ModuleList(
            TransformerBlock(
                cfg,
                is_core=True,
                use_swa=(cfg.swa_window > 0 and not cfg.use_deltanet and ((i + 1) % max(1, cfg.swa_full_every) != 0)),
                accept_value_residual=True,
                use_deltanet=(cfg.use_deltanet and ((i + 1) % max(1, cfg.deltanet_full_every) != 0)),
            )
            for i in range(cfg.n_core)
        )
        self.exit_blocks = nn.ModuleList(
            TransformerBlock(cfg, is_core=False, use_swa=False, accept_value_residual=True)
            for _ in range(cfg.n_exit)
        )

        self.loop_emb = nn.Parameter(torch.zeros(cfg.max_loops, 1, 1, cfg.d_model))
        self.loop_norm = RMSNorm(cfg.d_model)
        self.loop_alpha = nn.Parameter(torch.full((cfg.max_loops,), 0.8))
        self.norm = RMSNorm(cfg.d_model)
        self.mtp_head = ExitMTPHead(cfg.d_model) if cfg.mtp_weight > 0.0 else None

        # SENECA-X optional modules (strictly None when disabled -> 100% v3/v4 state_dict parity!)
        self.engram = (
            CompactEngramTable(cfg.engram_buckets, cfg.engram_dim, cfg.d_model)
            if cfg.engram_buckets > 0
            else None
        )
        self.mor_routers = (
            nn.ModuleList([nn.Linear(cfg.d_model, 1, bias=True) for _ in range(max(0, cfg.max_loops - 1))])
            if cfg.use_mor and cfg.max_loops > 1
            else None
        )
        self.last_mor_avg_loops: float = float(cfg.n_loops)

        self._rope_len = 0
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._swa_mask_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._bd_flex_cache: dict[tuple[int, int, str], object] = {}
        self._bd_noisy_mask_cache: dict[tuple[int, int, str, str], torch.Tensor] = {}

        self.apply(self._init_weights)

        res_scale = 1.0 / math.sqrt(2.0 * max(1, cfg.effective_layers))
        with torch.no_grad():
            for blk in list(self.entry_blocks) + list(self.core_blocks) + list(self.exit_blocks):
                if blk.proj is not None:
                    blk.proj.weight.mul_(res_scale)
                elif blk.deltanet is not None:
                    blk.deltanet.proj.weight.mul_(res_scale)
                    nn.init.constant_(blk.deltanet.alpha_proj.bias, 2.8)
                    nn.init.constant_(blk.deltanet.beta_proj.bias, -1.6)
                blk.down.weight.mul_(res_scale)
                if blk.loop_film_attn is not None:
                    blk.loop_film_attn.zero_()
                    blk.loop_film_mlp.zero_()
                if blk.v_res_weight is not None:
                    blk.v_res_weight.zero_()
            nn.init.normal_(self.loop_emb, mean=0.0, std=0.01)
            if self.engram is not None:
                nn.init.normal_(self.engram.table.weight, mean=0.0, std=0.01)
                nn.init.normal_(self.engram.proj.weight, mean=0.0, std=0.01)
                self.engram.gate.zero_()
            if self.mor_routers is not None:
                ratios = cfg.mor_keep_ratios
                for r_idx, rt in enumerate(self.mor_routers):
                    nn.init.normal_(rt.weight, mean=0.0, std=0.01)
                    lp_target = float(ratios[r_idx + 1]) if (r_idx + 1) < len(ratios) else float(ratios[-1])
                    lp_target = min(0.95, max(0.05, lp_target))
                    nn.init.constant_(rt.bias, math.log(lp_target / (1.0 - lp_target)))

    def set_engram_cpu_offload(self, enabled: bool) -> None:
        if self.engram is not None:
            self.engram.set_cpu_offload(enabled)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = max(self.cfg.context, seq_len)
        if self._rope_cos is None or self._rope_cos.device != device or self._rope_len < need:
            cos, sin = build_rope_tables(
                need,
                self.cfg.d_model // self.cfg.n_heads,
                base=self.cfg.rope_base,
                scale=self.cfg.rope_scale,
                device=device,
            )
            self._rope_cos = cos
            self._rope_sin = sin
            self._rope_len = need
        return self._rope_cos, self._rope_sin

    def _get_swa_mask(self, seq_len: int, device: torch.device) -> torch.Tensor | None:
        if self.cfg.swa_window <= 0 or seq_len <= self.cfg.swa_window:
            return None
        key = (seq_len, str(device))
        mask = self._swa_mask_cache.get(key)
        if mask is None:
            if len(self._swa_mask_cache) >= 4:
                self._swa_mask_cache.clear()
            mask = build_swa_causal_mask(seq_len, seq_len, self.cfg.swa_window, device)
            self._swa_mask_cache[key] = mask
        return mask

    def extend_context(self, new_context: int, new_rope_base: float = 500000.0, rope_scale: float = 1.0):
        """Phase-2 Long-Context RoPE Extension (e.g., 4k @ 50k -> 16k @ 500k ABF / YaRN)."""
        self.cfg.context = int(new_context)
        self.cfg.max_context = max(self.cfg.max_context, int(new_context))
        self.cfg.rope_base = float(new_rope_base)
        self.cfg.rope_scale = float(rope_scale)
        self._rope_cos = None
        self._rope_sin = None
        self._rope_len = 0
        self._swa_mask_cache.clear()
        self._bd_flex_cache.clear()
        self._bd_noisy_mask_cache.clear()

    def _get_bd_masks(
        self, seq_len: int, block_size: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[object | None, torch.Tensor | None]:
        """Returns cached (flex_block_mask, fallback_float_noisy_mask) for Block-Diffusion attention."""
        flex_key = (seq_len, block_size, str(device))
        if flex_key not in self._bd_flex_cache:
            if len(self._bd_flex_cache) >= 4:
                self._bd_flex_cache.clear()
            self._bd_flex_cache[flex_key] = build_block_diffusion_flex_mask(seq_len, block_size, device)
        bd_flex = None if _FLEX_ATTN_FAILED else self._bd_flex_cache[flex_key]
        if bd_flex is not None:
            return bd_flex, None
        m_key = (seq_len, block_size, str(device), str(dtype))
        bd_noisy = self._bd_noisy_mask_cache.get(m_key)
        if bd_noisy is None:
            if len(self._bd_noisy_mask_cache) >= 4:
                self._bd_noisy_mask_cache.clear()
            bd_noisy = build_block_diffusion_noisy_mask(seq_len, block_size, device, dtype)
            self._bd_noisy_mask_cache[m_key] = bd_noisy
        return None, bd_noisy

    def sample_train_loops(self, rng: random.Random | None = None, max_loops_cap: int | None = None) -> int:
        """Samples variable loop depth for adaptive 1x-5x training (optionally capped in early pretraining)."""
        lo = max(1, self.cfg.min_loops)
        hi = max(lo, min(self.cfg.max_loops, self.cfg.n_loops + 2))
        if max_loops_cap is not None:
            hi = max(lo, min(hi, int(max_loops_cap)))
        choices = list(range(lo, hi + 1))
        if len(choices) == 1:
            return choices[0]
        # Peak weight at cfg.n_loops, smooth tail toward shorter/deeper passes
        weights = [1.0 / (1.0 + abs(k - self.cfg.n_loops)) for k in choices]
        r = rng if rng is not None else random
        return r.choices(choices, weights=weights, k=1)[0]

    def _run_block(
        self,
        blk: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int = -1,
        v0: torch.Tensor | None = None,
        swa_mask: torch.Tensor | None = None,
        layer_idx: int = 0,
        bd_block_mask=None,
        bd_noisy_mask: torch.Tensor | None = None,
        bd_block_size: int = 0,
    ) -> torch.Tensor:
        gc = self.grad_checkpointing
        do_ckpt = False
        if self.training and gc:
            if gc in ("half", "selective"):
                do_ckpt = (layer_idx % 2) == 1
            else:
                do_ckpt = True
        if do_ckpt:
            if bd_block_size > 0:
                return checkpoint(
                    blk,
                    x,
                    cos,
                    sin,
                    loop_idx,
                    v0,
                    swa_mask,
                    False,
                    bd_block_mask,
                    bd_noisy_mask,
                    bd_block_size,
                    use_reentrant=False,
                )
            return checkpoint(
                blk,
                x,
                cos,
                sin,
                loop_idx,
                v0,
                swa_mask,
                False,
                use_reentrant=False,
            )
        if bd_block_size > 0:
            return blk(
                x,
                cos,
                sin,
                loop_idx=loop_idx,
                v0=v0,
                swa_mask=swa_mask,
                return_v=False,
                bd_block_mask=bd_block_mask,
                bd_noisy_mask=bd_noisy_mask,
                bd_block_size=bd_block_size,
            )
        return blk(x, cos, sin, loop_idx=loop_idx, v0=v0, swa_mask=swa_mask, return_v=False)

    def _forward_block_diffusion(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None,
        loops: int,
        use_ds: bool,
        return_logits: bool,
    ):
        """Looped Block-Diffusion LM (BD3-LM) forward pass: causal across blocks, bidirectional inside active block,
        where each core loop pass acts as an iterative denoising step."""
        b, t = ids.shape
        dev = ids.device
        blk_sz = max(4, int(self.cfg.diffusion_block_size))
        mask_id = self.cfg.vocab_size - 1

        if targets is None:
            # Standard forward (used by greedy/sampling callers) on clean sequence
            cos, sin = self._get_rope(t, dev)
            x = self.emb(ids)
            v0 = None
            lp_pos = 0
            for idx, blk in enumerate(self.entry_blocks):
                if idx == 0 and self.cfg.use_value_residual:
                    x, v0 = blk(x, cos, sin, loop_idx=-1, v0=None, swa_mask=None, return_v=True)
                else:
                    x = self._run_block(blk, x, cos, sin, loop_idx=-1, v0=v0, swa_mask=None, layer_idx=lp_pos)
                lp_pos += 1
            entry_anchor = x
            for lp in range(loops):
                step_in = self.loop_norm(x) + self.loop_emb[lp].to(x.dtype) + (0.15 * entry_anchor if lp > 0 else 0.0)
                y = step_in
                for blk in self.core_blocks:
                    y = self._run_block(blk, y, cos, sin, loop_idx=lp, v0=v0, swa_mask=None, layer_idx=lp_pos)
                    lp_pos += 1
                x = x + torch.sigmoid(self.loop_alpha[lp]).to(x.dtype) * (y - step_in)
            for blk in self.exit_blocks:
                x = self._run_block(blk, x, cos, sin, loop_idx=-1, v0=v0, swa_mask=None, layer_idx=lp_pos)
                lp_pos += 1
            return F.linear(self.norm(x), self.emb.weight), None

        # Trim to exact multiple of blk_sz (always >= blk_sz)
        t_eff = (t // blk_sz) * blk_sz
        if t_eff < blk_sz:
            t_eff = t
        x0_ids = ids[:, :t_eff]
        n_blks = max(1, t_eff // blk_sz)

        # Sample per-block corruption rate t_blk in [0.15, 0.95] (deterministic in eval for stable val_ppl!)
        if self.training:
            t_blk = torch.empty((b, n_blks), device=dev).uniform_(0.15, 0.95)
            u_rand = torch.rand((b, t_eff), device=dev)
        else:
            gen = torch.Generator(device="cpu").manual_seed(1337)
            t_blk = torch.full((b, n_blks), 0.50, device=dev)
            u_rand = torch.rand((b, t_eff), generator=gen).to(dev)

        t_tok = t_blk.repeat_interleave(blk_sz, dim=1)[:, :t_eff]
        masked = u_rand < t_tok
        # Guarantee at least 1 masked token per sequence
        no_mask = ~masked.any(dim=1)
        if no_mask.any():
            masked[no_mask, -1] = True

        xt_ids = torch.where(masked, torch.full_like(x0_ids, mask_id), x0_ids)
        # Concatenate [x_noisy | x_clean] -> (B, 2*t_eff) with shared per-stream RoPE positions 0..t_eff-1
        cat_ids = torch.cat((xt_ids, x0_ids), dim=1)
        cos_1, sin_1 = self._get_rope(t_eff, dev)
        cos = torch.cat((cos_1[:, :, :t_eff, :], cos_1[:, :, :t_eff, :]), dim=2)
        sin = torch.cat((sin_1[:, :, :t_eff, :], sin_1[:, :, :t_eff, :]), dim=2)

        x = self.emb(cat_ids)
        attn_dtype = torch.get_autocast_dtype("cuda") if (dev.type == "cuda" and torch.is_autocast_enabled("cuda")) else x.dtype
        bd_flex, bd_noisy = self._get_bd_masks(t_eff, blk_sz, dev, attn_dtype)
        v0 = None
        layer_pos = 0
        for idx, blk in enumerate(self.entry_blocks):
            if idx == 0 and self.cfg.use_value_residual:
                x, v0 = blk(
                    x,
                    cos,
                    sin,
                    loop_idx=-1,
                    v0=None,
                    swa_mask=None,
                    return_v=True,
                    bd_block_mask=bd_flex,
                    bd_noisy_mask=bd_noisy,
                    bd_block_size=blk_sz,
                )
            else:
                x = self._run_block(
                    blk,
                    x,
                    cos,
                    sin,
                    loop_idx=-1,
                    v0=v0,
                    swa_mask=None,
                    layer_idx=layer_pos,
                    bd_block_mask=bd_flex,
                    bd_noisy_mask=bd_noisy,
                    bd_block_size=blk_sz,
                )
            layer_pos += 1

        entry_anchor = x
        prev_loop_state: torch.Tensor | None = None
        for lp in range(loops):
            step_in = self.loop_norm(x) + self.loop_emb[lp].to(x.dtype)
            if lp > 0:
                step_in = step_in + 0.15 * entry_anchor
            y = step_in
            for blk in self.core_blocks:
                y = self._run_block(
                    blk,
                    y,
                    cos,
                    sin,
                    loop_idx=lp,
                    v0=v0,
                    swa_mask=None,
                    layer_idx=layer_pos,
                    bd_block_mask=bd_flex,
                    bd_noisy_mask=bd_noisy,
                    bd_block_size=blk_sz,
                )
                layer_pos += 1
            x = x + torch.sigmoid(self.loop_alpha[lp]).to(x.dtype) * (y - step_in)
            if lp == loops - 2:
                prev_loop_state = x

        for blk in self.exit_blocks:
            x = self._run_block(
                blk,
                x,
                cos,
                sin,
                loop_idx=-1,
                v0=v0,
                swa_mask=None,
                layer_idx=layer_pos,
                bd_block_mask=bd_flex,
                bd_noisy_mask=bd_noisy,
                bd_block_size=blk_sz,
            )
            layer_pos += 1

        h_noisy = self.norm(x[:, :t_eff, :])
        diff_targets = torch.where(masked, x0_ids, torch.full_like(x0_ids, -100))
        # Exact masked diffusion CE on noisy stream + small 0.1x causal AR grounding on clean stream
        loss = chunked_cross_entropy(
            h_noisy, self.emb.weight, diff_targets, z_weight=self.cfg.z_loss_weight, use_checkpoint=self.training
        )
        if self.training:
            h_clean = self.norm(x[:, t_eff : 2 * t_eff - 1, :])
            ar_ce = chunked_cross_entropy(h_clean, self.emb.weight, x0_ids[:, 1:], z_weight=0.0, use_checkpoint=True)
            loss = loss + 0.1 * ar_ce
            if use_ds and prev_loop_state is not None and self.cfg.deep_supervision_weight > 0.0:
                aux_ce = chunked_cross_entropy(
                    self.norm(prev_loop_state[:, :t_eff, :]), self.emb.weight, diff_targets, z_weight=0.0, use_checkpoint=True
                )
                loss = loss + self.cfg.deep_supervision_weight * aux_ce

        logits = F.linear(h_noisy, self.emb.weight) if return_logits else None
        return logits, loss

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops: int | None = None,
        deep_supervision: bool | None = None,
        run_mtp: bool = True,
        return_logits: bool = True,
    ):
        loops = self.cfg.n_loops if n_loops is None else max(1, min(self.cfg.max_loops, int(n_loops)))
        use_ds = (self.cfg.deep_supervision_weight > 0.0) if deep_supervision is None else bool(deep_supervision)
        if self.cfg.use_block_diffusion:
            return self._forward_block_diffusion(ids, targets, loops=loops, use_ds=use_ds, return_logits=return_logits)

        b, t = ids.shape
        cos, sin = self._get_rope(t, ids.device)
        swa_mask = self._get_swa_mask(t, ids.device)

        x = self.emb(ids)
        v0: torch.Tensor | None = None
        layer_pos = 0
        for idx, blk in enumerate(self.entry_blocks):
            if idx == 0 and self.cfg.use_value_residual:
                x, v0 = blk(x, cos, sin, loop_idx=-1, v0=None, swa_mask=None, return_v=True)
            else:
                x = self._run_block(blk, x, cos, sin, loop_idx=-1, v0=v0, swa_mask=None, layer_idx=layer_pos)
            layer_pos += 1

        if self.engram is not None:
            x = x + self.engram(ids, x.dtype)

        entry_anchor = x
        prev_loop_state: torch.Tensor | None = None
        mor_aux_loss = torch.zeros((), device=ids.device, dtype=torch.float32)
        total_tok_loops = float(t)  # Loop 0 always runs on 100% of tokens when n_core > 0

        if len(self.core_blocks) > 0:
            for lp in range(loops):
                if self.cfg.use_mor and self.mor_routers is not None and lp >= 1 and (lp - 1) < len(self.mor_routers):
                    ratios = self.cfg.mor_keep_ratios
                    keep_ratio = float(ratios[lp]) if lp < len(ratios) else float(ratios[-1])
                    # Strictly causal Token-Choice routing: depends ONLY on x[b, t], NEVER on future tokens t+1..T!
                    # (Avoids sequence-wide torch.topk causality leakage across prefix/suffix.)
                    router_logits = self.mor_routers[lp - 1](self.loop_norm(x)).squeeze(-1)  # (B, T)
                    probs = torch.sigmoid(router_logits)
                    if self.training and self.cfg.mor_aux_weight > 0.0:
                        mor_aux_loss = mor_aux_loss + (probs.float().mean() - keep_ratio).pow(2)

                    active_mask = probs >= 0.5  # strictly independent per token position t
                    total_tok_loops += float(active_mask.float().sum().item()) / max(1, b)

                    # Fast exact skip during token-by-token inference (or when no token exceeds threshold)
                    if not self.training and not active_mask.any():
                        pass
                    else:
                        step_in = self.loop_norm(x) + self.loop_emb[lp].to(x.dtype) + 0.15 * entry_anchor
                        y = step_in
                        for blk in self.core_blocks:
                            y = self._run_block(blk, y, cos, sin, loop_idx=lp, v0=v0, swa_mask=swa_mask, layer_idx=layer_pos)
                            layer_pos += 1
                        alpha = torch.sigmoid(self.loop_alpha[lp]).to(x.dtype)
                        # Straight-Through binary causal gate: exact 0.0 for halted tokens, differentiable via probs
                        gate_hard = active_mask.to(x.dtype)
                        gate = (gate_hard + (probs.to(x.dtype) - probs.to(x.dtype).detach())).unsqueeze(-1)
                        x = x + (alpha * gate * probs.to(x.dtype).unsqueeze(-1)) * (y - step_in)
                else:
                    step_in = self.loop_norm(x) + self.loop_emb[lp].to(x.dtype)
                    if lp > 0:
                        step_in = step_in + 0.15 * entry_anchor
                        total_tok_loops += float(t)
                    y = step_in
                    for blk in self.core_blocks:
                        y = self._run_block(blk, y, cos, sin, loop_idx=lp, v0=v0, swa_mask=swa_mask, layer_idx=layer_pos)
                        layer_pos += 1
                    alpha = torch.sigmoid(self.loop_alpha[lp]).to(x.dtype)
                    x = x + alpha * (y - step_in)
                if lp == loops - 2:
                    prev_loop_state = x

        self.last_mor_avg_loops = round(total_tok_loops / max(1, t), 3) if len(self.core_blocks) > 0 else 1.0

        for blk in self.exit_blocks:
            x = self._run_block(blk, x, cos, sin, loop_idx=-1, v0=v0, swa_mask=None, layer_idx=layer_pos)
            layer_pos += 1

        h = self.norm(x)
        if targets is None:
            return F.linear(h, self.emb.weight), None

        if not return_logits:
            # Chunked Cross-Entropy: cuts peak logits VRAM from ~6 GB down to ~96 MB!
            # During eval (`not self.training`), return PURE standard next-token CE (no z-loss, MTP, or aux losses!)
            eff_z = self.cfg.z_loss_weight if self.training else 0.0
            total_loss = chunked_cross_entropy(
                h, self.emb.weight, targets, z_weight=eff_z, use_checkpoint=self.training
            )
            if self.training:
                if use_ds and prev_loop_state is not None and self.cfg.deep_supervision_weight > 0.0:
                    aux_ce = chunked_cross_entropy(
                        self.norm(prev_loop_state), self.emb.weight, targets, z_weight=0.0, use_checkpoint=True
                    )
                    total_loss = total_loss + self.cfg.deep_supervision_weight * aux_ce
                if run_mtp and self.mtp_head is not None and self.cfg.mtp_weight > 0.0 and ids.shape[1] >= 2:
                    mtp_h = self.mtp_head(x[:, :-1], self.emb(ids[:, 1:]))
                    mtp_ce = chunked_cross_entropy(
                        mtp_h, self.emb.weight, targets[:, 1:], z_weight=0.0, use_checkpoint=True
                    )
                    total_loss = total_loss + self.cfg.mtp_weight * mtp_ce
                if self.cfg.use_mor and self.cfg.mor_aux_weight > 0.0:
                    total_loss = total_loss + self.cfg.mor_aux_weight * mor_aux_loss
            return None, total_loss

        logits = F.linear(h, self.emb.weight)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        if not self.training:
            # Standard autoregressive eval loss: pure next-token Cross-Entropy so exp(loss) == exact PPL!
            return logits, ce
        z_loss = logits.logsumexp(dim=-1).float().pow(2).mean()
        total_loss = ce + self.cfg.z_loss_weight * z_loss

        if use_ds and prev_loop_state is not None and self.cfg.deep_supervision_weight > 0.0:
            aux_logits = F.linear(self.norm(prev_loop_state), self.emb.weight)
            aux_ce = F.cross_entropy(
                aux_logits.reshape(-1, aux_logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            total_loss = total_loss + self.cfg.deep_supervision_weight * aux_ce

        if run_mtp and self.mtp_head is not None and self.cfg.mtp_weight > 0.0 and ids.shape[1] >= 2:
            mtp_targets = targets[:, 1:]
            next_emb = self.emb(ids[:, 1:])
            mtp_h = self.mtp_head(x[:, :-1], next_emb)
            mtp_logits = F.linear(mtp_h, self.emb.weight)
            mtp_ce = F.cross_entropy(
                mtp_logits.reshape(-1, mtp_logits.shape[-1]),
                mtp_targets.reshape(-1),
                ignore_index=-100,
            )
            mtp_ce = torch.nan_to_num(mtp_ce, nan=0.0)
            total_loss = total_loss + self.cfg.mtp_weight * mtp_ce
        if self.cfg.use_mor and self.cfg.mor_aux_weight > 0.0:
            total_loss = total_loss + self.cfg.mor_aux_weight * mor_aux_loss

        return logits, total_loss

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(arch_or_cfg: str | LoopedLMConfig | dict) -> SenecaLoopedLM:
    if isinstance(arch_or_cfg, str):
        if arch_or_cfg not in MODEL_PRESETS:
            raise ValueError(f"Unknown SENECA architecture preset: {arch_or_cfg!r}. Valid: {sorted(MODEL_PRESETS)}")
        cfg = replace(MODEL_PRESETS[arch_or_cfg])
    elif isinstance(arch_or_cfg, dict):
        fields = LoopedLMConfig.__dataclass_fields__
        cfg = LoopedLMConfig(**{k: v for k, v in arch_or_cfg.items() if k in fields})
    else:
        cfg = replace(arch_or_cfg)
    return SenecaLoopedLM(cfg)
