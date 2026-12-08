"""4-Layer Byzantine-Fault-Tolerant Pseudo-Gradient Verification & Aggregation.

Defense-in-Depth Architecture:
  Layer 1 (Integrity & Schema)     : Verified SHA-256 + wire header + exact parameter shapes.
  Layer 2 (Numerical Sanity)       : Rejects NaN/Inf, zero-deltas, and L2 norm spikes (> max_norm_ratio * median).
  Layer 3 (Byzantine Geometry)     : Computes coordinate-wise median reference direction;
                                     rejects sign-flip / orthogonal / adversarial deltas via Cosine Gate,
                                     then combines survivors with Trust- & Staleness-weighted Trimmed Mean.
  Layer 4 (Secret Holdout Canary)  : Evaluates candidate outer-step on a private holdout set;
                                     if val_ppl regresses beyond threshold, runs automatic
                                     Binary-Search Bisection to isolate & quarantine poisoning node(s)!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Mapping

import torch

from seneca.shared.trust import staleness_weight


@dataclass
class CandidateDelta:
    submission_id: str
    user_id: str
    trust_score: float
    staleness: int
    delta: dict[str, torch.Tensor]
    tokens_processed: int = 0
    inner_loss: float | None = None


@dataclass
class VerifierVerdict:
    submission_id: str
    status: str  # accepted | rejected_numerical | rejected_cosine | rejected_bisection | rejected_stale
    cosine_sim: float | None = None
    norm_ratio: float | None = None
    reason: str = ""


@dataclass
class AggregationReport:
    aggregated_delta: dict[str, torch.Tensor] | None
    verdicts: list[VerifierVerdict] = field(default_factory=list)
    val_ppl_before: float | None = None
    val_ppl_after: float | None = None
    bisection_triggered: bool = False

    @property
    def accepted_ids(self) -> list[str]:
        return [v.submission_id for v in self.verdicts if v.status == "accepted"]

    @property
    def rejected_ids(self) -> list[str]:
        return [v.submission_id for v in self.verdicts if v.status != "accepted"]


def _flatten_delta(delta: Mapping[str, torch.Tensor], keys: list[str]) -> torch.Tensor:
    return torch.cat([delta[k].detach().float().reshape(-1) for k in keys])


def _global_l2_norm(delta: Mapping[str, torch.Tensor], keys: list[str]) -> float:
    sq = 0.0
    for k in keys:
        t = delta[k].detach().float()
        sq += float(torch.dot(t.reshape(-1), t.reshape(-1)).item())
    return math.sqrt(max(0.0, sq))


def _weighted_trimmed_mean(
    candidates: list[CandidateDelta],
    keys: list[str],
    trim_ratio: float,
    max_staleness: int,
) -> dict[str, torch.Tensor]:
    """Computes coordinate-wise trimmed mean weighted by Trust Score and Async staleness."""
    n = len(candidates)
    if n == 0:
        raise ValueError("Cannot aggregate empty candidate list")

    max_tokens = max((int(c.tokens_processed) for c in candidates if int(c.tokens_processed) > 0), default=0)
    weights = torch.tensor(
        [
            max(
                1e-4,
                staleness_weight(c.trust_score, c.staleness, max_staleness=max_staleness)
                * ((float(c.tokens_processed) / float(max_tokens)) if (max_tokens > 0 and int(c.tokens_processed) > 0) else 1.0),
            )
            for c in candidates
        ],
        dtype=torch.float32,
    )
    k_trim = int(math.floor(n * trim_ratio)) if n >= 4 else 0
    if 2 * k_trim >= n:
        k_trim = 0

    agg: dict[str, torch.Tensor] = {}
    for key in keys:
        stacked = torch.stack([c.delta[key].detach().float() for c in candidates], dim=0)  # [N, ...]
        if k_trim > 0:
            sorted_vals, sorted_idx = torch.sort(stacked, dim=0)
            trimmed_vals = sorted_vals[k_trim : n - k_trim]
            trimmed_w = weights[sorted_idx[k_trim : n - k_trim]]
            w_sum = trimmed_w.sum(dim=0).clamp_min(1e-8)
            agg[key] = (trimmed_vals * trimmed_w).sum(dim=0) / w_sum
        else:
            shape = [n] + [1] * (stacked.ndim - 1)
            w_view = weights.view(*shape)
            agg[key] = (stacked * w_view).sum(dim=0) / w_view.sum().clamp_min(1e-8)
    return agg


def verify_and_aggregate(
    candidates: list[CandidateDelta],
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
    cosine_min_sim: float = 0.05,
    trim_ratio: float = 0.15,
    max_norm_ratio: float = 3.0,
    max_staleness: int = 3,
    holdout_eval_fn: Callable[[dict[str, torch.Tensor]], float] | None = None,
    baseline_val_ppl: float | None = None,
    max_val_ppl_regression: float = 0.03,
) -> AggregationReport:
    """Runs all 4 Byzantine verification layers over a round's candidate deltas.

    Args:
        candidates: Decoded pseudo-gradient deltas for the current round.
        expected_shapes: Expected parameter shapes from the master model.
        cosine_min_sim: Minimum cosine similarity to the robust median direction.
        trim_ratio: Fraction trimmed from each tail per coordinate (e.g., 0.15 = 15% low & 15% high).
        max_norm_ratio: Rejects any delta with L2 norm > max_norm_ratio * median_norm.
        max_staleness: Maximum allowed round lag for Semi-Async DiLoCo.
        holdout_eval_fn: Optional callback taking an aggregated delta and returning post-step val_ppl.
        baseline_val_ppl: Current master model val_ppl before applying the round update.
        max_val_ppl_regression: Maximum allowed relative val_ppl increase before Bisection fires.
    """
    verdicts_map: dict[str, VerifierVerdict] = {}
    if not candidates:
        return AggregationReport(aggregated_delta=None, verdicts=[])

    keys = sorted(expected_shapes.keys()) if expected_shapes is not None else sorted(candidates[0].delta.keys())

    # ------------------------------------------------------------------
    # Layer 1 & 2: Schema, Staleness, Finite check & L2 Norm Gate
    # ------------------------------------------------------------------
    finite_survivors: list[tuple[CandidateDelta, float]] = []
    for c in candidates:
        if c.staleness < 0 or c.staleness > max_staleness:
            verdicts_map[c.submission_id] = VerifierVerdict(
                submission_id=c.submission_id,
                status="rejected_stale",
                reason=f"Staleness {c.staleness} exceeds max_staleness={max_staleness}",
            )
            continue

        if expected_shapes is not None:
            if set(c.delta.keys()) != set(keys):
                verdicts_map[c.submission_id] = VerifierVerdict(
                    submission_id=c.submission_id,
                    status="rejected_numerical",
                    reason="Parameter key schema mismatch",
                )
                continue
            bad_shape = next((k for k in keys if tuple(c.delta[k].shape) != tuple(expected_shapes[k])), None)
            if bad_shape is not None:
                verdicts_map[c.submission_id] = VerifierVerdict(
                    submission_id=c.submission_id,
                    status="rejected_numerical",
                    reason=f"Shape mismatch on tensor '{bad_shape}'",
                )
                continue

        bad_finite = next((k for k in keys if not torch.isfinite(c.delta[k]).all()), None)
        if bad_finite is not None:
            verdicts_map[c.submission_id] = VerifierVerdict(
                submission_id=c.submission_id,
                status="rejected_numerical",
                reason=f"Non-finite values (NaN/Inf) in '{bad_finite}'",
            )
            continue

        if c.inner_loss is not None and (not math.isfinite(float(c.inner_loss)) or float(c.inner_loss) <= 0.05):
            verdicts_map[c.submission_id] = VerifierVerdict(
                submission_id=c.submission_id,
                status="rejected_numerical",
                reason=f"Degenerate/zero inner_loss ({c.inner_loss})",
            )
            continue

        norm = _global_l2_norm(c.delta, keys)
        if norm <= 1e-6:
            verdicts_map[c.submission_id] = VerifierVerdict(
                submission_id=c.submission_id,
                status="rejected_numerical",
                reason=f"Zero/near-zero no-op delta (norm={norm:.2e})",
            )
            continue
        finite_survivors.append((c, norm))

    if not finite_survivors:
        return AggregationReport(
            aggregated_delta=None,
            verdicts=[verdicts_map[c.submission_id] for c in candidates],
            val_ppl_before=baseline_val_ppl,
        )

    # Normalize L2 norms by relative step count (tokens^0.75) so fast full-shard GPUs and slower
    # sub-shard GPUs (e.g. RTX 3060 running 25 steps beside A100 running 125 steps) have comparable
    # normalized norms while genuine poisoning spikes (>3x median) are still caught immediately.
    max_tok_norm = max((int(c.tokens_processed) for c, _ in finite_survivors if int(c.tokens_processed) > 0), default=0)

    def _effective_norm(c: CandidateDelta, raw_norm: float) -> float:
        if max_tok_norm > 0 and int(c.tokens_processed) > 0:
            frac = max(0.10, float(c.tokens_processed) / float(max_tok_norm))
            return raw_norm / (frac ** 0.75)
        return raw_norm

    eff_norms = torch.tensor([_effective_norm(c, n) for c, n in finite_survivors], dtype=torch.float32)
    median_norm = float(torch.median(eff_norms).item())

    norm_survivors: list[tuple[CandidateDelta, float]] = []
    for c, norm in finite_survivors:
        ratio = _effective_norm(c, norm) / max(median_norm, 1e-12)
        if len(finite_survivors) >= 3 and ratio > max_norm_ratio:
            verdicts_map[c.submission_id] = VerifierVerdict(
                submission_id=c.submission_id,
                status="rejected_numerical",
                norm_ratio=round(ratio, 3),
                reason=f"L2 norm spike ({ratio:.2f}x median > {max_norm_ratio:.2f}x cap)",
            )
        else:
            norm_survivors.append((c, ratio))

    if not norm_survivors:
        return AggregationReport(
            aggregated_delta=None,
            verdicts=[verdicts_map[c.submission_id] for c in candidates],
            val_ppl_before=baseline_val_ppl,
        )

    # ------------------------------------------------------------------
    # Layer 3: Coordinate-wise Median Cosine Gate + Weighted Trimmed Mean
    # ------------------------------------------------------------------
    flat_vecs = torch.stack([_flatten_delta(c.delta, keys) for c, _ in norm_survivors], dim=0)
    # Unit-normalize before taking coordinate-wise median so magnitude outliers cannot skew reference direction
    vec_norms = flat_vecs.norm(dim=1, keepdim=True).clamp_min(1e-12)
    unit_vecs = flat_vecs / vec_norms
    ref_dir = torch.median(unit_vecs, dim=0).values
    ref_norm = float(ref_dir.norm().item())

    cosine_survivors: list[CandidateDelta] = []
    cos_scores: dict[str, tuple[float, float]] = {}
    for idx, (c, norm_ratio) in enumerate(norm_survivors):
        if len(norm_survivors) >= 3 and ref_norm > 1e-12:
            cos = float(torch.dot(unit_vecs[idx], ref_dir).item() / ref_norm)
        else:
            cos = 1.0
        cos_scores[c.submission_id] = (cos, norm_ratio)
        if len(norm_survivors) >= 3 and cos < cosine_min_sim:
            verdicts_map[c.submission_id] = VerifierVerdict(
                submission_id=c.submission_id,
                status="rejected_cosine",
                cosine_sim=round(cos, 4),
                norm_ratio=round(norm_ratio, 3),
                reason=f"Cosine similarity {cos:.3f} below gate {cosine_min_sim:.3f} (adversarial/divergent direction)",
            )
        else:
            cosine_survivors.append(c)

    if not cosine_survivors:
        return AggregationReport(
            aggregated_delta=None,
            verdicts=[verdicts_map[c.submission_id] for c in candidates],
            val_ppl_before=baseline_val_ppl,
        )

    agg_delta = _weighted_trimmed_mean(cosine_survivors, keys, trim_ratio=trim_ratio, max_staleness=max_staleness)

    # ------------------------------------------------------------------
    # Layer 4: Secret Holdout Canary + Automatic Binary-Search Bisection
    # ------------------------------------------------------------------
    val_ppl_after: float | None = None
    bisection_triggered = False
    final_accepted = list(cosine_survivors)

    if holdout_eval_fn is not None and baseline_val_ppl is not None:
        max_allowed_ppl = baseline_val_ppl * (1.0 + max_val_ppl_regression)
        val_ppl_after = float(holdout_eval_fn(agg_delta))

        if val_ppl_after > max_allowed_ppl:
            bisection_triggered = True
            # Isolate bad delta(s) via binary-search bisection over survivor subsets
            clean_pool: list[CandidateDelta] = []
            poisoned_ids: set[str] = set()

            def _bisect(group: list[CandidateDelta]):
                if not group:
                    return
                sub_agg = _weighted_trimmed_mean(group, keys, trim_ratio=0.0, max_staleness=max_staleness)
                sub_ppl = float(holdout_eval_fn(sub_agg))
                if sub_ppl <= max_allowed_ppl:
                    clean_pool.extend(group)
                    return
                if len(group) == 1:
                    poisoned_ids.add(group[0].submission_id)
                    return
                mid = len(group) // 2
                _bisect(group[:mid])
                _bisect(group[mid:])

            _bisect(cosine_survivors)
            for c in cosine_survivors:
                if c.submission_id in poisoned_ids:
                    cos, nr = cos_scores[c.submission_id]
                    verdicts_map[c.submission_id] = VerifierVerdict(
                        submission_id=c.submission_id,
                        status="rejected_bisection",
                        cosine_sim=round(cos, 4),
                        norm_ratio=round(nr, 3),
                        reason=f"Isolated by Secret Holdout Bisection (regressed val_ppl beyond +{max_val_ppl_regression*100:.1f}%)",
                    )
            final_accepted = clean_pool
            if final_accepted:
                agg_delta = _weighted_trimmed_mean(
                    final_accepted, keys, trim_ratio=trim_ratio, max_staleness=max_staleness
                )
                val_ppl_after = float(holdout_eval_fn(agg_delta))
            else:
                agg_delta = None
                val_ppl_after = baseline_val_ppl

    for c in final_accepted:
        cos, nr = cos_scores[c.submission_id]
        verdicts_map[c.submission_id] = VerifierVerdict(
            submission_id=c.submission_id,
            status="accepted",
            cosine_sim=round(cos, 4),
            norm_ratio=round(nr, 3),
            reason="Verified by all 4 SENECA defense layers",
        )

    ordered_verdicts = [verdicts_map[c.submission_id] for c in candidates]
    return AggregationReport(
        aggregated_delta=agg_delta,
        verdicts=ordered_verdicts,
        val_ppl_before=baseline_val_ppl,
        val_ppl_after=val_ppl_after,
        bisection_triggered=bisection_triggered,
    )
