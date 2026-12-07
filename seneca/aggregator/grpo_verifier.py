"""Phase-2 Deterministic Verifiable GRPO Sandbox (RLVR).

Why Verifiable RL (GRPO) is uniquely suited for community decentralization:
  - Contributors run expensive autoregressive rollout generation (G=8..16 completions/prompt)
    on their consumer GPUs.
  - The Aggregator NEVER trusts self-reported rewards — it deterministically re-verifies
    exact math answers and isolated Python unit tests in milliseconds before assigning
    group-relative advantages!
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
import subprocess
import sys
import tempfile
from pathlib import Path


@dataclass
class GRPOVerificationResult:
    passed: bool
    reward: float
    format_bonus: float
    reason: str
    extracted_answer: str = ""


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([^\n]+)")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def _normalize_number(raw: str) -> Fraction | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace(" ", "")
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None
    try:
        return Fraction(cleaned)
    except Exception:
        try:
            return Fraction(float(cleaned)).limit_denominator(10**6)
        except Exception:
            return None


def extract_math_answer(completion: str) -> str:
    boxed = _BOXED_RE.findall(completion)
    if boxed:
        return boxed[-1].strip()
    hashed = _HASH_RE.findall(completion)
    if hashed:
        return hashed[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", completion)
    return nums[-1].strip() if nums else ""


def verify_math_completion(
    completion: str,
    ground_truth: str,
    require_think_tags: bool = False,
) -> GRPOVerificationResult:
    """Deterministically verifies numeric/fractional math reasoning completions."""
    has_think = bool(_THINK_RE.search(completion))
    fmt_bonus = 0.1 if has_think else 0.0
    if require_think_tags and not has_think:
        return GRPOVerificationResult(
            passed=False,
            reward=0.0,
            format_bonus=0.0,
            reason="Missing <think>...</think> reasoning block",
        )

    extracted = extract_math_answer(completion)
    if not extracted:
        return GRPOVerificationResult(
            passed=False,
            reward=fmt_bonus,
            format_bonus=fmt_bonus,
            reason="No numeric answer found",
        )

    pred_num = _normalize_number(extracted)
    gold_num = _normalize_number(ground_truth)
    if pred_num is not None and gold_num is not None:
        ok = abs(float(pred_num - gold_num)) <= 1e-6
    else:
        ok = extracted.strip().lower() == ground_truth.strip().lower()

    if ok:
        return GRPOVerificationResult(
            passed=True,
            reward=1.0 + fmt_bonus,
            format_bonus=fmt_bonus,
            reason="Exact math match",
            extracted_answer=extracted,
        )
    return GRPOVerificationResult(
        passed=False,
        reward=fmt_bonus,
        format_bonus=fmt_bonus,
        reason=f"Mismatch: got {extracted!r}, expected {ground_truth!r}",
        extracted_answer=extracted,
    )


def extract_python_code(completion: str) -> str:
    m = _CODE_FENCE_RE.findall(completion)
    if m:
        return m[-1].strip()
    return completion.strip()


def verify_python_completion(
    completion: str,
    unit_tests: str,
    timeout_sec: float = 3.0,
) -> GRPOVerificationResult:
    """Executes model-generated Python code against deterministic unit tests in an isolated subprocess."""
    code = extract_python_code(completion)
    has_think = bool(_THINK_RE.search(completion))
    fmt_bonus = 0.1 if has_think else 0.0

    # Static guard against obviously unsafe operations (full prod runs inside Docker/gVisor with --network=none)
    forbidden = ("os.system", "subprocess", "socket", "urllib", "http.client", "shutil.rmtree", "__import__")
    for token in forbidden:
        if token in code:
            return GRPOVerificationResult(
                passed=False,
                reward=0.0,
                format_bonus=0.0,
                reason=f"Blocked forbidden sandbox token: {token}",
            )

    script = f"{code}\n\n# --- SENECA Deterministic Unit Tests ---\n{unit_tests}\n"
    with tempfile.TemporaryDirectory(prefix="seneca_grpo_") as tmpdir:
        test_file = Path(tmpdir) / "candidate.py"
        test_file.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(test_file)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return GRPOVerificationResult(
                passed=False,
                reward=0.0,
                format_bonus=fmt_bonus,
                reason=f"Execution timed out after {timeout_sec:.1f}s",
            )

    if proc.returncode == 0:
        return GRPOVerificationResult(
            passed=True,
            reward=1.0 + fmt_bonus,
            format_bonus=fmt_bonus,
            reason="All unit tests passed",
        )
    err = (proc.stderr or proc.stdout or "Assertion failed").strip().splitlines()[-1][:160]
    return GRPOVerificationResult(
        passed=False,
        reward=fmt_bonus,
        format_bonus=fmt_bonus,
        reason=f"Tests failed: {err}",
    )


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Computes zero-mean, unit-variance GRPO group-relative advantages A_i = (r_i - mean) / (std + eps)."""
    if not rewards:
        return []
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = var_r**0.5
    return [round((r - mean_r) / (std_r + eps), 6) for r in rewards]
