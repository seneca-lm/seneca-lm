"""Unit tests for LoopedLM v4 (`SENECA-mini-preview`), Muon+AdamW, Hybrid SWA & 16k RoPE extension."""
from __future__ import annotations

import numpy as np
import torch

from seneca.client.autocalib import CalibrationPlan, HardwareProfile
from seneca.client.trainer import train_inner_diloco_round
from seneca.shared.models import MODEL_PRESETS, build_model
from seneca.shared.optim import build_muon_adamw, zeropower_via_newtonschulz5


def test_seneca_mini_preview_config_and_param_budget():
    cfg = MODEL_PRESETS["seneca_mini_preview"]
    assert cfg.arch == "looped_v4_450m"
    assert cfg.use_loop_film is True
    assert cfg.use_value_residual is True
    assert cfg.swa_window == 2048
    assert cfg.swa_full_every == 4
    assert cfg.context == 4096
    assert cfg.max_context == 16384
    assert cfg.min_effective_layers == 22
    assert cfg.max_effective_layers == 78
    assert cfg.mtp_weight == 0.2

    # Estimate exact param count analytically via meta device (instant, 0 MB RAM)
    with torch.device("meta"):
        m = build_model("seneca_mini_preview")
        n_params = m.param_count()
        assert m.mtp_head is not None
    assert 448_000_000 <= n_params <= 465_000_000, f"Unexpected param count: {n_params:,}"


def test_v4_adaptive_loops_film_value_res_swa_and_16k_rope_extension():
    torch.manual_seed(42)
    m = build_model("looped_v4_tiny")
    m.train()

    # Verify Hybrid SWA pattern on core blocks (swa_full_every=2 -> alternating SWA / full)
    swa_flags = [blk.swa_window > 0 for blk in m.core_blocks]
    assert swa_flags == [True, False, True, False]
    assert all(blk.loop_film_attn is not None for blk in m.core_blocks)
    assert m.entry_blocks[0].v_res_weight is None
    assert all(blk.v_res_weight is not None for blk in m.core_blocks)

    # Sequence longer than swa_window=32 exercises SWA causal mask path
    ids = torch.randint(0, m.cfg.vocab_size, (2, 48))
    tgt = torch.randint(0, m.cfg.vocab_size, (2, 48))

    for loops in (1, 2, 3, 5):
        logits, loss = m(ids, tgt, n_loops=loops)
        assert logits.shape == (2, 48, m.cfg.vocab_size)
        assert torch.isfinite(loss)

    # Backward pass updates loop_film, v_res_weight, and exit MTP head
    _, loss = m(ids, tgt, n_loops=3, deep_supervision=True)
    loss.backward()
    assert m.core_blocks[0].loop_film_attn.grad is not None
    assert m.core_blocks[0].v_res_weight.grad is not None
    assert m.mtp_head is not None and m.mtp_head.proj.weight.grad is not None

    # Masked SFT targets (all -100 on t+2) must stay finite
    masked_tgt = tgt.clone()
    masked_tgt[:, 1:] = -100
    _, masked_loss = m(ids, masked_tgt, n_loops=2)
    assert torch.isfinite(masked_loss)

    # Chunked Cross-Entropy (return_logits=False) must match full-logits loss within float tolerance
    m.grad_checkpointing = "half"
    _, full_loss = m(ids, tgt, n_loops=2, deep_supervision=False, run_mtp=True, return_logits=True)
    none_logits, chunk_loss = m(ids, tgt, n_loops=2, deep_supervision=False, run_mtp=True, return_logits=False)
    assert none_logits is None
    assert abs(float(full_loss.item()) - float(chunk_loss.item())) < 1e-4
    chunk_loss.backward()
    assert m.emb.weight.grad is not None and torch.isfinite(m.emb.weight.grad).all()
    m.grad_checkpointing = False

    # Phase-2 Long-Context RoPE extension (e.g. 64 -> 192 with rope_base=500,000)
    m.eval()
    m.extend_context(new_context=192, new_rope_base=500000.0)
    assert m.cfg.context == 192
    assert m.cfg.rope_base == 500000.0
    long_ids = torch.randint(0, m.cfg.vocab_size, (1, 160))
    with torch.no_grad():
        long_logits, _ = m(long_ids, n_loops=2)
    assert long_logits.shape == (1, 160, m.cfg.vocab_size)
    assert torch.isfinite(long_logits).all()


def test_muon_adamw_orthogonality_convergence_and_diloco_round(tmp_path):
    # Verify 5-step quintic Newton-Schulz compresses singular values near 1 and dramatically lowers condition number
    torch.manual_seed(0)
    g = torch.randn(16, 32)
    sv_raw = torch.linalg.svdvals(g)
    q = zeropower_via_newtonschulz5(g, steps=5)
    sv = torch.linalg.svdvals(q)
    assert (sv.max() / sv.min()).item() < (sv_raw.max() / sv_raw.min()).item()
    assert sv.min().item() > 0.5 and sv.max().item() < 1.35
    gram = q @ q.T
    off_diag = gram - torch.diag(torch.diag(gram))
    assert off_diag.abs().mean().item() < 0.08

    # Verify Muon+AdamW splits params cleanly and decreases loss on v4 tiny model
    torch.manual_seed(7)
    m = build_model("looped_v4_tiny")
    opt = build_muon_adamw(m, adamw_lr=1e-3, muon_lr=0.02)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["use_muon"] is True
    assert opt.param_groups[1]["use_muon"] is False

    ids = torch.randint(0, m.cfg.vocab_size, (2, 40))
    tgt = torch.roll(ids, shifts=-1, dims=1)
    losses = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        _, loss = m(ids, tgt, n_loops=2)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected MuonAdamW loss drop, got {losses}"

    # Verify full DiLoCo inner round with auto Muon+AdamW + variable loops + checkpoint resume
    hw = HardwareProfile(
        os_name="Windows",
        backend="cpu",
        device_str="cpu",
        gpu_name="CPU",
        vram_gb=8.0,
        supports_bf16=False,
    )
    plan = CalibrationPlan(
        micro_batch=2,
        seq_len=40,
        grad_accum=1,
        grad_checkpointing=True,
        dtype_name="float32",
        effective_batch_tokens=80,
    )
    tokens = np.random.default_rng(123).integers(0, m.cfg.vocab_size, size=4096, dtype=np.uint16)
    res = train_inner_diloco_round(
        model=m,
        tokens=tokens,
        hw=hw,
        plan=plan,
        inner_steps=4,
        optimizer_name="auto",
        variable_loops=True,
        resume_path=tmp_path / "snap.pt",
    )
    assert res.steps_completed == 4
    assert len(res.delta_bytes) > 64
    assert res.mean_loss > 0
