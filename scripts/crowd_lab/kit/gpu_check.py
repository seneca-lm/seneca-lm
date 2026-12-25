"""Local startup check, run in a separate process with the candidate interpreter."""
import importlib.metadata
import importlib.util
import re
import sys

TORCH_ONLY = 42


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


def main(mode, key):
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
    print('GPU:', torch.cuda.get_device_name(0), '| PyTorch', torch.__version__, '|', detail)
    return 0 if ready else TORCH_ONLY


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
