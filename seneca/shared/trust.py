"""SENECA Trust Score (0-100) & Perry-Rhodan-inspired Rank Engine.

Trust scores govern:
  1. Aggregation weight in the DiLoCo outer step (protects against Sybil / anonymous trolls)
  2. Spot-check & canary verification frequency
  3. Maximum concurrent GPUs per account / IP
  4. Public leaderboard rank badge
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrustTier:
    name: str
    min_score: int
    agg_weight: float
    spot_check_prob: float
    max_gpus: int
    can_verify_rl: bool


TRUST_TIERS: tuple[TrustTier, ...] = (
    TrustTier(name="Sentinel",      min_score=90, agg_weight=1.00, spot_check_prob=0.02, max_gpus=16, can_verify_rl=True),
    TrustTier(name="Trusted Core",  min_score=70, agg_weight=1.00, spot_check_prob=0.05, max_gpus=8,  can_verify_rl=False),
    TrustTier(name="Verified Node", min_score=30, agg_weight=0.85, spot_check_prob=0.20, max_gpus=4,  can_verify_rl=False),
    TrustTier(name="Cadet",         min_score=0,  agg_weight=0.25, spot_check_prob=1.00, max_gpus=1,  can_verify_rl=False),
)

START_TRUST_ANON = 15
START_TRUST_OAUTH = 35


def tier_for_score(score: float) -> TrustTier:
    s = max(0.0, min(100.0, float(score)))
    for tier in TRUST_TIERS:
        if s >= tier.min_score:
            return tier
    return TRUST_TIERS[-1]


def staleness_weight(trust_score: float, staleness_rounds: int, max_staleness: int = 3) -> float:
    """Combines trust-tier weight and Async-DiLoCo staleness decay w = w_trust / (1 + staleness)."""
    if staleness_rounds < 0 or staleness_rounds > max_staleness:
        return 0.0
    tier = tier_for_score(trust_score)
    return tier.agg_weight / (1.0 + staleness_rounds)


def update_trust_score(current: float, event: str, streak: int = 0) -> tuple[float, bool]:
    """Updates a contributor's trust score and returns (new_score, should_quarantine).

    Events:
      - 'round_accepted'   : clean update included in outer step
      - 'spot_check_pass'  : passed randomized recompute verification
      - 'lease_expired'    : abandoned lease without submitting
      - 'numerical_error'  : NaN/Inf/norm spike (often unstable OC or broken VRAM)
      - 'poison_detected'  : failed Cosine Gate or Holdout Bisection -> immediate quarantine
    """
    score = float(current)
    quarantine = False

    if event == "round_accepted":
        # Smooth diminishing gains above 80 so Sentinel status requires sustained reliability
        gain = 3.0 if score < 70 else (1.5 if score < 90 else 0.5)
        if streak > 0 and streak % 5 == 0:
            gain += 1.0
        score = min(100.0, score + gain)
    elif event == "spot_check_pass":
        score = min(100.0, score + 4.0)
    elif event == "lease_expired":
        score = max(0.0, score - 5.0)
    elif event == "numerical_error":
        score = max(0.0, score - 25.0)
    elif event == "poison_detected":
        score = max(0.0, score - 50.0)
        quarantine = True
    else:
        raise ValueError(f"Unknown trust event: {event!r}")

    return round(score, 2), quarantine
