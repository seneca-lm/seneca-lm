"""Cross-platform GPU detection & VRAM/Precision auto-calibration for SENECA nodes.

Supported backends & default precisions:
  - CUDA (NVIDIA)  : bfloat16 (Ampere+/RTX 30/40/50/L4/H100), float16 + GradScaler (Turing/RTX 20xx/T4),
                     or explicit float32 override
  - ROCm (AMD)     : bfloat16 (RDNA3/4, R9700, MI250/300), or explicit float32/float16 override
  - MPS  (macOS)   : float32 by default (maximally stable on Apple Silicon unified memory)
  - CPU            : float32
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import platform
import subprocess
import torch


VALID_PRECISIONS = ("auto", "bf16", "fp16", "fp32")


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    backend: str  # cuda | rocm | mps | cpu
    device_str: str
    gpu_name: str
    vram_gb: float
    supports_bf16: bool


@dataclass(frozen=True)
class CalibrationPlan:
    micro_batch: int
    seq_len: int
    grad_accum: int
    grad_checkpointing: bool
    dtype_name: str  # bfloat16 | float16 | float32
    effective_batch_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_macos_mps_budget_gb() -> float:
    """Estimates safe GPU memory budget on Apple Silicon (~65% of Unified RAM)."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2.0, check=False)
        if out.returncode == 0 and out.stdout.strip().isdigit():
            total_gb = int(out.stdout.strip()) / (1024**3)
            return round(max(8.0, total_gb * 0.65), 1)
    except Exception:
        pass
    return 12.0


def _detect_macos_chip_name() -> str:
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2.0, check=False)
        if out.returncode == 0 and out.stdout.strip():
            return f"{out.stdout.strip()} (MPS)"
    except Exception:
        pass
    return "Apple Silicon GPU (MPS)"


def detect_hardware(force_cpu: bool = False) -> HardwareProfile:
    os_name = platform.system().lower()
    if not force_cpu and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        is_rocm = getattr(torch.version, "hip", None) is not None
        backend = "rocm" if is_rocm else "cuda"
        vram_gb = round(props.total_memory / (1024**3), 2)
        bf16_ok = True if is_rocm else bool(torch.cuda.is_bf16_supported())
        return HardwareProfile(
            os_name=os_name,
            backend=backend,
            device_str="cuda:0",
            gpu_name=props.name,
            vram_gb=vram_gb,
            supports_bf16=bf16_ok,
        )
    if not force_cpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return HardwareProfile(
            os_name=os_name,
            backend="mps",
            device_str="mps",
            gpu_name=_detect_macos_chip_name(),
            vram_gb=_detect_macos_mps_budget_gb(),
            supports_bf16=False,  # default to stable fp32 on MPS
        )
    return HardwareProfile(
        os_name=os_name,
        backend="cpu",
        device_str="cpu",
        gpu_name=f"CPU ({platform.processor() or platform.machine()})",
        vram_gb=8.0,
        supports_bf16=False,
    )


def resolve_dtype_name(backend: str, supports_bf16: bool, precision: str = "auto") -> str:
    """Resolves the exact PyTorch dtype name across CUDA, ROCm, MPS, and CPU."""
    p = (precision or "auto").lower().strip()
    if p not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported precision {precision!r}. Choose from {VALID_PRECISIONS}.")

    if p == "fp32":
        return "float32"
    if p == "bf16":
        if backend in ("cuda", "rocm"):
            return "bfloat16"
        return "float32"
    if p == "fp16":
        if backend in ("cuda", "rocm"):
            return "float16"
        return "float32"

    # precision == "auto"
    if backend == "rocm":
        return "bfloat16"
    if backend == "cuda":
        return "bfloat16" if supports_bf16 else "float16"
    # MPS (macOS) and CPU default to float32 for numerical stability
    return "float32"


def calibrate_for_vram(
    vram_gb: float,
    seq_len: int = 2048,
    target_effective_tokens: int = 65_536,
    supports_bf16: bool = True,
    backend: str = "cuda",
    precision: str = "auto",
    low_vram: bool = False,
) -> CalibrationPlan:
    """Computes safe micro_batch, grad_accum, checkpointing & precision for any GPU/VRAM tier."""
    dtype_name = resolve_dtype_name(backend=backend, supports_bf16=supports_bf16, precision=precision)
    # fp32 uses ~2x activation/weight memory vs bf16/fp16 -> scale effective VRAM tier down conservatively
    eff_vram = vram_gb * (0.55 if (dtype_name == "float32" and backend != "cpu") else 1.0)

    if backend == "cpu":
        micro_batch = 1
        grad_ckpt = False
    elif low_vram and backend in ("cuda", "rocm") and dtype_name == "bfloat16":
        # Stage-D CPU optimizer + gradient-hook offload frees ~10-12 GiB on 4-10 GB consumer GPUs:
        # choose dynamic micro_batch so 8-10 GB cards hit the fast B=4 sweet spot and 4-6 GB cards stay safe.
        grad_ckpt = True
        if eff_vram >= 7.5:
            micro_batch = 4 if seq_len <= 4096 else 2
        elif eff_vram >= 5.5:
            micro_batch = 2
        else:
            micro_batch = 1
    elif eff_vram >= 64.0:
        micro_batch = 8
        grad_ckpt = False
    elif eff_vram >= 28.0:
        micro_batch = 4
        grad_ckpt = True
    elif eff_vram >= 20.0:
        micro_batch = 2
        grad_ckpt = True
    elif eff_vram >= 10.0:
        micro_batch = 2
        grad_ckpt = True
    else:
        micro_batch = 1
        grad_ckpt = True

    tokens_per_micro = max(1, micro_batch * seq_len)
    grad_accum = max(1, round(target_effective_tokens / tokens_per_micro))
    eff_tokens = micro_batch * seq_len * grad_accum
    return CalibrationPlan(
        micro_batch=micro_batch,
        seq_len=seq_len,
        grad_accum=grad_accum,
        grad_checkpointing=grad_ckpt,
        dtype_name=dtype_name,
        effective_batch_tokens=eff_tokens,
    )
