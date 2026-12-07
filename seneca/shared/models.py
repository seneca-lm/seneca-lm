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


class TransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: LoopedLMConfig,
        is_core: bool = False,
        use_swa: bool = False,
        accept_value_residual: bool = False,
    ):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.swa_window = cfg.swa_window if use_swa else 0

        self.norm1 = RMSNorm(cfg.d_model)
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
        if accept_value_residual and cfg.use_value_residual:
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
    ):
        b, t, c = x.shape
        s1 = self.loop_film_attn[loop_idx] if (self.loop_film_attn is not None and loop_idx >= 0) else None
        h = self.norm1(x, scale_mod=s1)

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
        if self.n_rep > 1 and not use_native_gqa:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            v_attn = v

        if self.swa_window > 0 and t > self.swa_window:
            mask = swa_mask if swa_mask is not None else build_swa_causal_mask(t, t, self.swa_window, x.device)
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
                use_swa=(cfg.swa_window > 0 and ((i + 1) % max(1, cfg.swa_full_every) != 0)),
                accept_value_residual=True,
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

        self._rope_len = 0
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._swa_mask_cache: dict[tuple[int, str], torch.Tensor] = {}

        self.apply(self._init_weights)

        res_scale = 1.0 / math.sqrt(2.0 * max(1, cfg.effective_layers))
        with torch.no_grad():
            for blk in list(self.entry_blocks) + list(self.core_blocks) + list(self.exit_blocks):
                blk.proj.weight.mul_(res_scale)
                blk.down.weight.mul_(res_scale)
                if blk.loop_film_attn is not None:
                    blk.loop_film_attn.zero_()
                    blk.loop_film_mlp.zero_()
                if blk.v_res_weight is not None:
                    blk.v_res_weight.zero_()
            nn.init.normal_(self.loop_emb, mean=0.0, std=0.01)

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
    ) -> torch.Tensor:
        gc = self.grad_checkpointing
        do_ckpt = False
        if self.training and gc:
            if gc in ("half", "selective"):
                do_ckpt = (layer_idx % 2) == 1
            else:
                do_ckpt = True
        if do_ckpt:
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
        return blk(x, cos, sin, loop_idx=loop_idx, v0=v0, swa_mask=swa_mask, return_v=False)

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
        cos, sin = self._get_rope(ids.shape[1], ids.device)
        swa_mask = self._get_swa_mask(ids.shape[1], ids.device)

        x = self.emb(ids)
        v0: torch.Tensor | None = None
        layer_pos = 0
        for idx, blk in enumerate(self.entry_blocks):
            if idx == 0 and self.cfg.use_value_residual:
                x, v0 = blk(x, cos, sin, loop_idx=-1, v0=None, swa_mask=None, return_v=True)
            else:
                x = self._run_block(blk, x, cos, sin, loop_idx=-1, v0=v0, swa_mask=None, layer_idx=layer_pos)
            layer_pos += 1

        entry_anchor = x
        prev_loop_state: torch.Tensor | None = None
        for lp in range(loops):
            step_in = self.loop_norm(x) + self.loop_emb[lp].to(x.dtype)
            if lp > 0:
                step_in = step_in + 0.15 * entry_anchor
            y = step_in
            for blk in self.core_blocks:
                y = self._run_block(blk, y, cos, sin, loop_idx=lp, v0=v0, swa_mask=swa_mask, layer_idx=layer_pos)
                layer_pos += 1
            alpha = torch.sigmoid(self.loop_alpha[lp]).to(x.dtype)
            x = x + alpha * (y - step_in)
            if lp == loops - 2:
                prev_loop_state = x

        for blk in self.exit_blocks:
            x = self._run_block(blk, x, cos, sin, loop_idx=-1, v0=v0, swa_mask=None, layer_idx=layer_pos)
            layer_pos += 1

        h = self.norm(x)
        if targets is None:
            return F.linear(h, self.emb.weight), None

        if not return_logits:
            # Chunked Cross-Entropy: cuts peak logits VRAM from ~6 GB down to ~96 MB!
            total_loss = chunked_cross_entropy(
                h, self.emb.weight, targets, z_weight=self.cfg.z_loss_weight, use_checkpoint=self.training
            )
            if use_ds and self.training and prev_loop_state is not None and self.cfg.deep_supervision_weight > 0.0:
                aux_ce = chunked_cross_entropy(
                    self.norm(prev_loop_state), self.emb.weight, targets, z_weight=0.0, use_checkpoint=self.training
                )
                total_loss = total_loss + self.cfg.deep_supervision_weight * aux_ce
            if run_mtp and self.mtp_head is not None and self.cfg.mtp_weight > 0.0 and ids.shape[1] >= 2:
                mtp_h = self.mtp_head(x[:, :-1], self.emb(ids[:, 1:]))
                mtp_ce = chunked_cross_entropy(
                    mtp_h, self.emb.weight, targets[:, 1:], z_weight=0.0, use_checkpoint=self.training
                )
                total_loss = total_loss + self.cfg.mtp_weight * mtp_ce
            return None, total_loss

        logits = F.linear(h, self.emb.weight)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        z_loss = logits.logsumexp(dim=-1).float().pow(2).mean()
        total_loss = ce + self.cfg.z_loss_weight * z_loss

        if use_ds and self.training and prev_loop_state is not None and self.cfg.deep_supervision_weight > 0.0:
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
