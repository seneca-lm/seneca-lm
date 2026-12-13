"""Mandatory architecture invariant tests for SENECA-X models (Causality, Engram Gradients, Pure Eval PPL).

Run on CPU or GPU before any pretraining run:
    python tests/test_seneca_x_invariants.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seneca.shared.models import MODEL_PRESETS, build_model
from seneca.shared.optim import build_muon_adamw


def test_prefix_invariance_all_ar_presets(device: str = "cpu") -> None:
    """Verifies strict autoregressive causality (max logit diff == 0.0 on identical prefix with altered suffix)."""
    ar_presets = [
        "seneca_x_e0_dense",
        "seneca_x_e1_looped",
        "seneca_x_e6_deltanet",
        "seneca_x_e7_engram",
        "seneca_x_e8_deltanet_engram",
        "seneca_x_e9_causal_mor",
        "seneca_x_e10_deltanet_127m",
    ]
    torch.manual_seed(123)
    prefix = torch.randint(10, 40000, (1, 64), device=device)
    s1 = torch.cat([prefix, torch.randint(10, 40000, (1, 64), device=device)], dim=1)
    s2 = torch.cat([prefix, torch.randint(10, 40000, (1, 64), device=device)], dim=1)

    for arch in ar_presets:
        m = build_model(arch).to(device).eval()
        # Non-zero router & engram gate to test worst-case active routing!
        with torch.no_grad():
            if m.engram is not None:
                m.engram.gate.fill_(0.25)
            if m.mor_routers is not None:
                for rt in m.mor_routers:
                    torch.nn.init.normal_(rt.weight, std=0.1)
            l1, _ = m(s1, targets=None)
            l2, _ = m(s2, targets=None)
        leak = float((l1[:, :64, :] - l2[:, :64, :]).abs().max().item())
        print(f"  [Causality] {arch:28s} | prefix_max_diff = {leak:.8f}", flush=True)
        assert leak < 1e-5, f"CAUSALITY LEAK in {arch}: {leak}"


def test_engram_gradient_flow(device: str = "cpu") -> None:
    """Verifies Engram gate, projection, and table rows receive non-zero gradients and affect logits."""
    for arch in ("seneca_x_e7_engram", "seneca_x_e8_deltanet_engram"):
        torch.manual_seed(42)
        m = build_model(arch).to(device).train()
        opt = build_muon_adamw(m, adamw_lr=1e-3, weight_decay=0.05)

        table_before = m.engram.table.weight.detach().clone()
        x = torch.randint(10, 40000, (2, 128), device=device)
        y = torch.randint(10, 40000, (2, 128), device=device)

        # Step 1: breaks gate=0 symmetry via non-zero proj.weight
        # Step 2: propagates gradients through non-zero gate into proj & table rows!
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            _, loss = m(x, y, return_logits=False)
            loss.backward()
            opt.step()

        gate_abs = float(m.engram.gate.detach().abs().max().item())
        proj_grad_abs = float(m.engram.proj.weight.grad.abs().max().item()) if m.engram.proj.weight.grad is not None else 0.0
        table_grad_abs = float(m.engram.table.weight.grad.abs().max().item()) if m.engram.table.weight.grad is not None else 0.0
        changed_rows = int(((m.engram.table.weight.detach() - table_before).abs().max(dim=1).values > 0).sum().item())

        m.eval()
        with torch.no_grad():
            l_on, _ = m(x[:1], targets=None)
            saved = m.engram.gate.detach().clone()
            m.engram.gate.zero_()
            l_off, _ = m(x[:1], targets=None)
            m.engram.gate.copy_(saved)
        abl_diff = float((l_on - l_off).abs().max().item())
        print(
            f"  [EngramFlow] {arch:27s} | gate={gate_abs:.6f} | proj_g={proj_grad_abs:.6f} | "
            f"tbl_g={table_grad_abs:.6f} | rows={changed_rows} | abl_diff={abl_diff:.6f}",
            flush=True,
        )
        assert gate_abs > 1e-6, f"Dead Engram gate in {arch}!"
        assert proj_grad_abs > 1e-7, f"Dead Engram proj grad in {arch}!"
        assert table_grad_abs > 1e-7, f"Dead Engram table grad in {arch}!"
        assert changed_rows > 50, f"Too few updated Engram rows ({changed_rows}) in {arch}!"
        assert abl_diff > 1e-6, f"Engram ablation had zero effect in {arch}!"


def test_pure_eval_perplexity(device: str = "cpu") -> None:
    """Verifies model.eval() returns PURE next-token Cross-Entropy (zero MTP / Z-loss / MoR-aux pollution)."""
    torch.manual_seed(7)
    x = torch.randint(10, 40000, (1, 128), device=device)
    y = torch.randint(10, 40000, (1, 128), device=device)
    for arch in ("seneca_x_e1_looped", "seneca_x_e8_deltanet_engram", "seneca_x_e9_causal_mor", "seneca_x_e10_deltanet_127m"):
        m = build_model(arch).to(device).eval()
        with torch.no_grad():
            logits, loss_with_logits = m(x, y, return_logits=True)
            _, loss_chunked = m(x, y, return_logits=False)
            ref_ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        d1 = abs(float(loss_with_logits.item()) - float(ref_ce.item()))
        d2 = abs(float(loss_chunked.item()) - float(ref_ce.item()))
        print(f"  [PureEvalCE] {arch:27s} | diff_full={d1:.2e} | diff_chunked={d2:.2e}", flush=True)
        assert d1 < 1e-5 and d2 < 1e-4, f"Eval loss contaminated in {arch}: d1={d1}, d2={d2}"


def test_sequence_length_edge_cases(device: str = "cpu") -> None:
    """Verifies exact logit shapes across T=1,2,3,63,64,65 (guards Engram T=1 pad bug & DeltaNet chunk pad)."""
    for arch in ("seneca_x_e0_dense", "seneca_x_e6_deltanet", "seneca_x_e8_deltanet_engram", "seneca_x_e10_deltanet_127m"):
        m = build_model(arch).to(device).eval()
        with torch.no_grad():
            for t in (1, 2, 3, 63, 64, 65):
                ids = torch.randint(10, 40000, (1, t), device=device)
                logits, _ = m(ids, targets=None)
                assert tuple(logits.shape) == (1, t, m.cfg.vocab_size), (
                    f"Shape mismatch in {arch} at T={t}: got {tuple(logits.shape)}"
                )
        print(f"  [SeqLens]    {arch:27s} | T=1,2,3,63,64,65 exact shapes OK", flush=True)


def test_optimizer_decoupled_and_no_synthetic_fallback() -> None:
    """Verifies Dense E0 selects MuonAdamW (not AdamW) and missing shards refuse synthetic fallback."""
    from seneca.client.autocalib import HardwareProfile, calibrate_for_vram
    from seneca.client.trainer import load_token_shard, resolve_low_vram, train_inner_diloco_round
    import numpy as np

    # 1. Missing shard MUST raise RuntimeError in production
    missing = Path("/tmp/nonexistent_seneca_shard_99999.bin")
    try:
        load_token_shard(missing, vocab_size=49152, allow_synthetic=False)
        raise AssertionError("load_token_shard silently fabricated synthetic tokens!")
    except RuntimeError:
        pass
    print("  [ShardGuard] Missing shard raises RuntimeError (no silent synthetic fallback) OK", flush=True)

    # 2. Dense E0 (use_loop_film=False) MUST get MuonAdamW when optimizer_name is default/'muon'/'auto'
    m = build_model("looped_tiny")
    m.cfg.use_loop_film = False
    hw = HardwareProfile(os_name="linux", backend="cpu", device_str="cpu", gpu_name="CPU", vram_gb=8.0, supports_bf16=False)
    plan = calibrate_for_vram(vram_gb=8.0, seq_len=32, target_effective_tokens=64, supports_bf16=False, backend="cpu")
    toks = np.arange(512, dtype=np.uint16) % m.cfg.vocab_size
    res = train_inner_diloco_round(m, toks, hw, plan, inner_steps=1, optimizer_name="auto")
    assert res.optimizer_used == "MuonAdamW", f"Expected MuonAdamW even with use_loop_film=False, got {res.optimizer_used}"
    res_adam = train_inner_diloco_round(m, toks, hw, plan, inner_steps=1, optimizer_name="adamw")
    assert res_adam.optimizer_used == "AdamW", f"Explicit adamw failed: {res_adam.optimizer_used}"
    print(f"  [Optimizer]  use_loop_film=False -> auto={res.optimizer_used}, explicit={res_adam.optimizer_used} OK", flush=True)

    # 3. Unified Stage-D Low-VRAM resolution on 6 GB & 8 GB BF16 consumer GPUs
    hw8 = HardwareProfile(os_name="linux", backend="cuda", device_str="cuda:0", gpu_name="RTX 4060", vram_gb=8.0, supports_bf16=True)
    assert resolve_low_vram(hw8, "bfloat16") is True
    plan8 = calibrate_for_vram(vram_gb=8.0, seq_len=4096, target_effective_tokens=65536, supports_bf16=True, backend="cuda", low_vram=True)
    assert plan8.seq_len == 4096 and plan8.micro_batch == 4, f"Unexpected 8GB Stage-D plan: {plan8}"
    hw4 = HardwareProfile(os_name="linux", backend="cuda", device_str="cuda:0", gpu_name="RTX 3050 4GB", vram_gb=4.0, supports_bf16=True)
    plan4 = calibrate_for_vram(vram_gb=4.0, seq_len=4096, target_effective_tokens=65536, supports_bf16=True, backend="cuda", low_vram=True)
    assert plan4.seq_len == 4096 and plan4.micro_batch == 1, f"Unexpected 4GB Stage-D plan: {plan4}"
    print(f"  [StageDPlan] 8GB->B={plan8.micro_batch}@4k, 4GB->B={plan4.micro_batch}@4k OK", flush=True)

    # 4. E10 parameter-matched control vs E8
    n_e8 = sum(p.numel() for p in build_model("seneca_x_e8_deltanet_engram").parameters())
    n_e10 = sum(p.numel() for p in build_model("seneca_x_e10_deltanet_127m").parameters())
    rel_diff = abs(n_e10 - n_e8) / n_e8
    print(f"  [E10Match]   E8={n_e8/1e6:.2f}M vs E10={n_e10/1e6:.2f}M (diff={100*rel_diff:.2f}%)", flush=True)
    assert rel_diff < 0.02, f"E10 param count too far from E8: {n_e10} vs {n_e8}"


if __name__ == "__main__":
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Running SENECA-X Invariant Suite on {dev}...", flush=True)
    test_prefix_invariance_all_ar_presets(dev)
    test_engram_gradient_flow(dev)
    test_pure_eval_perplexity(dev)
    test_sequence_length_edge_cases(dev)
    test_optimizer_decoupled_and_no_synthetic_fallback()
    print("ALL SENECA-X INVARIANT TESTS PASSED!", flush=True)
