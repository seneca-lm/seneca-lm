"""Tests for Phase-2 Verifiable GRPO Sandbox & Client Auto-VRAM Calibration."""
from __future__ import annotations

from seneca.aggregator.grpo_verifier import (
    compute_group_advantages,
    verify_math_completion,
    verify_python_completion,
)
from seneca.client.autocalib import calibrate_for_vram


def test_grpo_math_verifier():
    good = "<think>6 * 7 = 42.</think>\nTherefore the answer is \\boxed{42}."
    r1 = verify_math_completion(good, "42")
    assert r1.passed is True
    assert r1.reward == 1.1  # 1.0 exact + 0.1 <think> format bonus

    frac = "<think>3 divided by 4 is 0.75.</think>\n#### 0.75"
    r2 = verify_math_completion(frac, "3/4")
    assert r2.passed is True

    wrong = "<think>guess</think> \\boxed{41}"
    r3 = verify_math_completion(wrong, "42")
    assert r3.passed is False
    assert r3.reward < 0.5


def test_grpo_python_sandbox_verifier():
    tests = "assert add_fib(0) == 0\nassert add_fib(6) == 8\n"

    good_code = """<think>Compute Fibonacci iteratively.</think>
```python
def add_fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
```"""
    r_ok = verify_python_completion(good_code, tests, timeout_sec=3.0)
    assert r_ok.passed is True
    assert r_ok.reward == 1.1

    bad_code = "```python\ndef add_fib(n): return 999\n```"
    r_fail = verify_python_completion(bad_code, tests, timeout_sec=3.0)
    assert r_fail.passed is False

    # Infinite loop must be terminated cleanly by timeout
    loop_code = "```python\ndef add_fib(n):\n    while True: pass\n```"
    r_timeout = verify_python_completion(loop_code, tests, timeout_sec=0.6)
    assert r_timeout.passed is False
    assert "timed out" in r_timeout.reason.lower()

    # Forbidden OS call must be blocked statically
    evil_code = "```python\nimport os\nos.system('echo hacked')\ndef add_fib(n): return 0\n```"
    r_blocked = verify_python_completion(evil_code, tests, timeout_sec=1.0)
    assert r_blocked.passed is False
    assert "forbidden" in r_blocked.reason.lower()


def test_grpo_group_advantages_zero_mean():
    adv = compute_group_advantages([1.1, 1.1, 0.1, 0.0, 0.1, 1.1, 0.0, 0.1])
    assert abs(sum(adv)) < 1e-4
    assert adv[0] > 0 and adv[3] < 0


def test_vram_auto_calibration_consistent_effective_batch():
    for vram in (8.0, 12.0, 16.0, 24.0, 32.0, 80.0):
        plan = calibrate_for_vram(vram_gb=vram, seq_len=2048, target_effective_tokens=65_536, supports_bf16=True, backend="cuda")
        assert plan.effective_batch_tokens == 65_536
        assert plan.dtype_name == "bfloat16"
        if vram <= 48.0:
            assert plan.grad_checkpointing is True
        else:
            assert plan.grad_checkpointing is False


def test_precision_matrix_cuda_rocm_mps():
    # CUDA: bf16 on Ampere+, fp16 on Turing/older without bf16, explicit fp32 override
    p_cuda_bf16 = calibrate_for_vram(24.0, backend="cuda", supports_bf16=True, precision="auto")
    assert p_cuda_bf16.dtype_name == "bfloat16"

    p_cuda_fp16 = calibrate_for_vram(12.0, backend="cuda", supports_bf16=False, precision="auto")
    assert p_cuda_fp16.dtype_name == "float16"

    p_cuda_fp32 = calibrate_for_vram(24.0, backend="cuda", supports_bf16=True, precision="fp32")
    assert p_cuda_fp32.dtype_name == "float32"
    assert p_cuda_fp32.grad_checkpointing is True  # conservative fp32 VRAM scaling

    # AMD ROCm: defaults to bf16
    p_rocm = calibrate_for_vram(32.0, backend="rocm", supports_bf16=True, precision="auto")
    assert p_rocm.dtype_name == "bfloat16"

    # Apple Silicon macOS MPS: defaults to stable fp32
    p_mps = calibrate_for_vram(24.0, backend="mps", supports_bf16=False, precision="auto")
    assert p_mps.dtype_name == "float32"
    assert p_mps.effective_batch_tokens == 65_536
