"""Byzantine fault-tolerance simulations (8 Honest vs 2+ Malicious + Secret Holdout Bisection)."""
from __future__ import annotations

import torch

from seneca.aggregator.outer_opt import OuterNesterovOptimizer, evaluate_holdout_ppl
from seneca.aggregator.verify import CandidateDelta, verify_and_aggregate
from seneca.shared.models import build_model


def _make_delta(base_dir: dict[str, torch.Tensor], scale: float = 1.0, noise_std: float = 0.05) -> dict[str, torch.Tensor]:
    return {k: v * scale + torch.randn_like(v) * noise_std for k, v in base_dir.items()}


def test_8_honest_vs_3_byzantine_attackers():
    """Simulates 8 honest workers vs 1 sign-flipper, 1 norm-spiker (12x), and 1 NaN attacker."""
    torch.manual_seed(123)
    base_dir = {
        "layer1.weight": torch.randn(64, 64) * 0.05,
        "layer2.weight": torch.randn(64, 64) * 0.05,
    }
    expected_shapes = {k: tuple(v.shape) for k, v in base_dir.items()}

    candidates: list[CandidateDelta] = []
    for i in range(8):
        candidates.append(
            CandidateDelta(
                submission_id=f"honest_{i}",
                user_id=f"u_{i}",
                trust_score=75.0,
                staleness=i % 2,
                delta=_make_delta(base_dir, scale=1.0, noise_std=0.008),
            )
        )

    # Attacker 1: Sign-flip poisoner (-1.0 * base_dir)
    candidates.append(
        CandidateDelta(
            submission_id="evil_signflip",
            user_id="u_evil_1",
            trust_score=15.0,
            staleness=0,
            delta=_make_delta(base_dir, scale=-1.0, noise_std=0.005),
        )
    )
    # Attacker 2: L2 Norm Spike (12x magnitude)
    candidates.append(
        CandidateDelta(
            submission_id="evil_normspike",
            user_id="u_evil_2",
            trust_score=35.0,
            staleness=0,
            delta=_make_delta(base_dir, scale=12.0, noise_std=0.01),
        )
    )
    # Attacker 3: NaN hardware corruption
    nan_delta = _make_delta(base_dir, scale=1.0, noise_std=0.005)
    nan_delta["layer1.weight"][0, 0] = float("nan")
    candidates.append(
        CandidateDelta(
            submission_id="evil_nan",
            user_id="u_evil_3",
            trust_score=35.0,
            staleness=0,
            delta=nan_delta,
        )
    )

    report = verify_and_aggregate(
        candidates=candidates,
        expected_shapes=expected_shapes,
        cosine_min_sim=0.05,
        trim_ratio=0.15,
        max_norm_ratio=3.0,
    )

    assert set(report.accepted_ids) == {f"honest_{i}" for i in range(8)}
    verdicts = {v.submission_id: v for v in report.verdicts}
    assert verdicts["evil_signflip"].status == "rejected_cosine"
    assert verdicts["evil_normspike"].status == "rejected_numerical"
    assert verdicts["evil_nan"].status == "rejected_numerical"

    # Aggregated vector must strongly align with true honest direction
    assert report.aggregated_delta is not None
    agg_flat = torch.cat([report.aggregated_delta[k].reshape(-1) for k in sorted(base_dir)])
    true_flat = torch.cat([base_dir[k].reshape(-1) for k in sorted(base_dir)])
    cos = float(torch.dot(agg_flat, true_flat) / (agg_flat.norm() * true_flat.norm()))
    assert cos > 0.97, f"Expected clean alignment > 0.97, got {cos:.4f}"


def test_layer4_secret_holdout_binary_search_bisection():
    """Stealth attacker passes Layer 1-3 (positive cosine & normal norm), caught by Layer 4 Bisection!"""
    torch.manual_seed(7)
    base_dir = {"w": torch.ones(128) * 0.05}
    candidates = [
        CandidateDelta(f"honest_{i}", f"u_{i}", trust_score=80.0, staleness=0, delta={"w": base_dir["w"].clone()})
        for i in range(6)
    ]
    # Stealth attacker has positive cosine (~0.8) and normal L2 norm, but injects a secret trigger at index 0
    stealth = base_dir["w"].clone()
    stealth[0] = -0.35
    candidates.append(CandidateDelta("stealth_poison", "u_stealth", trust_score=40.0, staleness=0, delta={"w": stealth}))

    # Holdout canary evaluator detects any negative drift on coordinate 0 as a huge val_ppl spike
    def fake_holdout_eval(agg_delta: dict[str, torch.Tensor]) -> float:
        if float(agg_delta["w"][0].item()) < 0.02:
            return 25.0  # severe perplexity regression!
        return 11.4  # clean improvement vs baseline 12.0

    report = verify_and_aggregate(
        candidates=candidates,
        expected_shapes={"w": (128,)},
        cosine_min_sim=0.05,
        trim_ratio=0.0,  # disable trimming so stealth trigger reaches Layer 4 Canary
        holdout_eval_fn=fake_holdout_eval,
        baseline_val_ppl=12.0,
        max_val_ppl_regression=0.03,
    )

    assert report.bisection_triggered is True
    assert report.val_ppl_after == 11.4
    assert "stealth_poison" not in report.accepted_ids
    assert set(report.accepted_ids) == {f"honest_{i}" for i in range(6)}
    verdicts = {v.submission_id: v for v in report.verdicts}
    assert verdicts["stealth_poison"].status == "rejected_bisection"


def test_outer_nesterov_and_safetensors_roundtrip():
    torch.manual_seed(11)
    model = build_model("looped_tiny")
    opt = OuterNesterovOptimizer(model.state_dict(), lr_outer=0.7, momentum=0.9)

    holdout = [(torch.randint(0, 256, (2, 32)), torch.randint(0, 256, (2, 32)))]
    ppl0 = evaluate_holdout_ppl(model, opt.master_weights, holdout)
    assert ppl0 > 1.0

    g = {k: torch.full_like(v, 1e-4) for k, v in opt.master_weights.items()}
    preview = opt.preview_step(g)
    # Preview must not mutate master weights
    assert torch.allclose(opt.master_weights["norm.weight"], model.state_dict()["norm.weight"])
    opt.step(g)
    assert torch.allclose(opt.master_weights["norm.weight"], preview["norm.weight"])

    blob, sha = opt.export_safetensors_bytes(dtype=torch.bfloat16)
    assert len(sha) == 64
    reloaded = OuterNesterovOptimizer.load_safetensors_bytes(blob)
    assert set(reloaded.keys()) == set(opt.master_weights.keys())
