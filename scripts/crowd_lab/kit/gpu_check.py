"""Local startup check, run in a separate process with the candidate interpreter."""
import importlib.metadata
import importlib.util
import hashlib
import json
import os
import platform
import re
import sys

TORCH_ONLY = 42
DRIVER_FAILED = 44


class DriverError(RuntimeError):
    pass


def device_key(torch, ready, detail):
    """Hash local device and runtime details inside the selected interpreter."""
    props = torch.cuda.get_device_properties(0)
    identity = getattr(props, 'uuid', None)
    if not identity or not str(identity).lower().removeprefix('gpu-').strip('0-'):
        # ROCm sometimes exposes a zero UUID. Match the same PCI slot as the worker.
        if not torch.version.hip:
            raise RuntimeError('No GPU identifier available')
        import ctypes
        hip = ctypes.CDLL('libamdhip64.so')
        buf = ctypes.create_string_buffer(64)
        if hip.hipDeviceGetPCIBusId(buf, len(buf), 0) or not buf.value:
            raise RuntimeError('No GPU address available')
        identity = buf.value.decode('ascii')
    fields = [platform.system(), platform.release(), sys.version, sys.prefix,
              props.name, props.total_memory, str(identity),
              getattr(props, 'gcnArchName', ''), torch.cuda.get_device_capability(0),
              torch.__version__, torch.version.cuda, torch.version.hip, ready, detail]
    for var in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'):
        fields.append(os.environ.get(var))
    for package in ('bitsandbytes', 'fla-core', 'triton', 'triton-windows', 'pytorch-triton-rocm'):
        try:
            fields.append(importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            fields.append(None)
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest(), props.total_memory // 2**20


def check_acceleration(torch):
    """Mirror the pinned Crowd-v1.7 worker's version and import requirements."""
    details = []
    compatible = True
    try:
        fla = importlib.metadata.version('fla-core')
    except importlib.metadata.PackageNotFoundError:
        fla = None
    if fla != '0.6.2':
        details.append(f"fla-core {fla or 'missing'} (need 0.6.2)")
        compatible = False
    else:
        details.append(f'FLA {fla}')
    try:
        import triton
        ver = triton.__version__
        parts = re.match(r'^(\d+)\.(\d+)(?:\.(\d+))?', ver)
        version = tuple(map(int, parts.groups('0'))) if parts else ()
        blackwell = not torch.version.hip and torch.cuda.get_device_capability(0)[0] >= 10
        minimum = (3, 7, 1) if blackwell else (3, 3, 0)
        if version < minimum:
            details.append(f"Triton {ver} (need {'.'.join(map(str, minimum))} or newer)")
            compatible = False
        else:
            details.append(f'Triton {ver}')
    except Exception as exc:
        details.append(import_problem('triton', exc))
        compatible = False
    report = ', '.join(details)
    if not compatible:
        return False, report
    # Importing FLA can silently select a CPU fallback. Force the actual driver
    # (including cuda_utils on a cold Windows cache) before importing the op.
    try:
        from triton.runtime import driver
        target = driver.active.get_current_target()
        if target.backend != ('hip' if torch.version.hip else 'cuda'):
            raise RuntimeError('Unexpected Triton device')
        if not torch.version.hip:
            driver.active.utils.get_device_properties(0)
    except Exception as exc:
        raise DriverError('Triton driver initialization failed') from exc
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        if not callable(chunk_gated_delta_rule):
            return False, report + ' | FLA Gated DeltaNet kernel unavailable'
    except Exception as exc:
        return False, report + ' | ' + import_problem('fla', exc)
    return True, report + ' | Gated DeltaNet imports passed'


def import_problem(name, exc):
    if isinstance(exc, ModuleNotFoundError) and exc.name == name:
        return name + ' missing'
    return f'{name} import failed ({type(exc).__name__})'


def async_device(target):
    """Probe only the selected backend in an isolated interpreter. No downloads."""
    import torch
    import psutil
    for name in ('numpy','requests','psutil','safetensors','rich','einops','transformers','huggingface_hub'):
        if not importlib.util.find_spec(name):
            sys.exit('missing '+name)
    if target in ('cpu','mps'):
        if target=='mps' and not torch.backends.mps.is_available():
            sys.exit('MPS unavailable')
        if psutil.virtual_memory().available < 20*2**30:
            sys.exit('Allow at least 20 GiB of free system memory')
        memory = psutil.virtual_memory().total//2**20
        identity = [target, platform.machine(), platform.system(), sys.prefix,
                    torch.__version__, os.cpu_count(), memory]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        backend = target.upper()
    else:
        if not torch.cuda.is_available() or not (torch.version.cuda or torch.version.hip):
            sys.exit('CUDA or ROCm unavailable')
        backend = 'ROCM' if torch.version.hip else 'CUDA'
        if target=='auto' and torch.cuda.is_bf16_supported(including_emulation=False):
            return main('existing','')
        from bitsandbytes.optim import AdamW8bit
        try:
            key, memory = device_key(torch,False,'fp32')
        except (RuntimeError, OSError, AttributeError):
            key, memory = '-', torch.cuda.get_device_properties(0).total_memory//2**20
    print('SENECA_BACKEND',backend)
    print('SENECA_DEVICE',key,memory)
    print('Async |',backend,'Torch FP32 | PyTorch',torch.__version__)
    return 43


def main(mode, key):
    if mode=='async':
        return async_device(key)
    need = [name for name in ('numpy','torch','bitsandbytes','psutil','requests','safetensors',
                             'rich','einops','transformers','huggingface_hub')
            if importlib.util.find_spec(name) is None]
    if need:
        sys.exit('missing '+', '.join(need))
    import torch
    if not torch.cuda.is_available():
        sys.exit('No usable GPU in this PyTorch installation')
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        sys.exit('The GPU does not support native BF16')
    if not (torch.version.hip or torch.version.cuda):
        sys.exit('CUDA or ROCm required')
    from bitsandbytes.optim import AdamW8bit
    if mode != 'existing':
        import numpy, psutil, requests, safetensors, rich, einops, transformers, huggingface_hub
        from bitsandbytes.cextension import lib
        if not getattr(lib,'compiled_with_cuda',False):
            sys.exit('bitsandbytes could not load its GPU library')
        if not torch.version.hip and key.startswith('rocm'):
            sys.exit('Expected ROCm PyTorch')
        if not torch.version.cuda and key.startswith('cu'):
            sys.exit('Expected CUDA PyTorch')
    ready, detail = check_acceleration(torch)
    print('SENECA_BACKEND', 'ROCM' if torch.version.hip else 'CUDA')
    try:
        print('SENECA_DEVICE', *device_key(torch, ready, detail))
    except Exception:
        pass  # Missing optional device metadata disables reuse, never startup.
    print('GPU:', torch.cuda.get_device_name(0), '| PyTorch', torch.__version__, '|', detail)
    return 0 if ready else TORCH_ONLY


if __name__ == '__main__':
    try:
        sys.exit(main(*sys.argv[1:]))
    except DriverError:
        sys.exit(DRIVER_FAILED)
