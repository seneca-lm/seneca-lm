"""Opt-in runtime for the SENECA launcher. Never install into an existing interpreter."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import urllib.request

from gpu_check import TORCH_ONLY, DRIVER_FAILED

ROOT = Path(__file__).resolve().parent
_probed = {}
_backends = {}
_async_profiles = {}
WIN = os.name == 'nt'
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
EXE = Path('Scripts/python.exe' if WIN else 'bin/python')
PIP_URL = ('https://files.pythonhosted.org/packages/81/58/267b69da183283de67d6f1567dca30b7725f556a5a96451a096e426097e4/'
           'pip-26.3.1-py3-none-any.whl')
PIP_HASH = '5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb'
PACKAGES = (
    'bitsandbytes==0.50.2', 'fla-core==0.6.2', 'einops==0.8.2',
    'transformers==5.27.1', 'numpy>=1.26,<3', 'requests>=2.32,<3', 'psutil>=6,<8',
    'rich>=13,<16', 'safetensors>=0.8,<1', 'huggingface-hub>=2.4,<3',
    'sentencepiece==0.2.3', 'tiktoken==0.14.0', 'fastapi==0.168.4', 'uvicorn==0.58.0',
)
PIP_RUNNER = """
import runpy, sys
if sys.prefix == sys.base_prefix:
    sys.exit('Expected an isolated virtual environment.')
sys.path.insert(0,sys.argv.pop(1))
runpy.run_module('pip',run_name='__main__')
"""


def packages(key):
    wheels = json.loads((ROOT / 'wheels.json').read_text('ascii'))[key]
    pins = list(wheels.values())
    if '/windows/' in key:
        pins.append('triton-windows==3.9.0.post30')
    elif key.startswith('cu'):
        pins.append('triton==3.8.0')
    return [*pins, *PACKAGES]


def install(target, key, *, baseline=False):
    """target must be a new, private directory. No global pip or ensurepip needed."""
    import venv
    venv.EnvBuilder(with_pip=False).create(target)
    return install_packages(target, key, baseline=baseline)


def install_packages(target, key, *, baseline=False, extras_only=False):
    """Only for a new SENECA runtime, never the participant's interpreter."""
    py = target / EXE
    pins = packages(key)
    if baseline:
        # Linux PyTorch itself requires Triton. Never break that dependency.
        pins = [p for p in pins if not p.startswith(('fla-core==','triton-windows=='))]
    elif extras_only:
        # Do not fetch a multi-GB PyTorch URL a second time.
        pins = [p for p in pins if p.startswith(('fla-core==','triton-windows=='))]
    with tempfile.TemporaryDirectory(dir=target) as scratch:
        wheel = Path(scratch) / PIP_URL.rsplit('/', 1)[1]
        with urllib.request.urlopen(PIP_URL, timeout=60) as response:
            payload = response.read(4 << 20)
        if hashlib.sha256(payload).hexdigest() != PIP_HASH:
            raise RuntimeError('pip download failed verification. Reopen the launcher to retry.')
        wheel.write_bytes(payload)
        env = {k:v for k,v in os.environ.items() if not k.upper().startswith(('PIP_', 'PYTHON', 'UV_'))}
        env.update(PIP_CONFIG_FILE=os.devnull, TMPDIR=scratch, TEMP=scratch, TMP=scratch)
        base = [str(py), '-I', '-B', '-c', PIP_RUNNER, str(wheel), '--isolated', '--no-input',
                '--require-virtualenv', '--disable-pip-version-check', '--no-cache-dir']
        subprocess.run([*base, 'install', '--only-binary=:all:', '--index-url', 'https://pypi.org/simple',
                        '--timeout', '90', '--no-compile', *pins], check=True, env=env,
                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        subprocess.run([*base, 'check'], check=True, env=env, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    return py


def first_device():
    """Probe and worker must agree. Keep empty masks and respect explicit ordering."""
    cuda = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    hip = os.environ.get('HIP_VISIBLE_DEVICES', cuda).split(',')[0]
    return dict(CUDA_VISIBLE_DEVICES=cuda, HIP_VISIBLE_DEVICES=hip)


class TritonFailed(RuntimeError):
    """The selected BF16 accelerator cannot initialize the Triton driver."""


def workspace(scratch):
    # Windows tcc can fail to create cuda_utils.def under SenecaF17.
    # Use a private system-temp directory, but keep both compiler caches warm.
    scratch.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix='sl-', dir=os.getenv('TEMP') if WIN else scratch,
                                       ignore_cleanup_errors=True)


def worker_env(temp, scratch):
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(
        ('HF_','HUGGING','CROWDGPT','CROWD_','PYTHON','AWS_','SENECA','TORCHINDUCTOR_','TRITON_'))
        and not any(s in k.upper() for s in ('TOKEN','SECRET','PASSWORD','API_KEY'))}
    env.update(HOME=temp,USERPROFILE=temp,APPDATA=temp,LOCALAPPDATA=temp,XDG_CACHE_HOME=temp,
        XDG_DATA_HOME=temp,XDG_CONFIG_HOME=temp,TMPDIR=temp,TMP=temp,TEMP=temp,
        TORCHINDUCTOR_CACHE_DIR=str(scratch/'inductor'),TRITON_CACHE_DIR=str(scratch/'triton'),
        HF_HUB_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TRANSFORMERS_OFFLINE='1',
        HF_DATASETS_OFFLINE='1',CROWDGPT_NO_UPDATE='1',PYTHONNOUSERSITE='1',
        PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',
        TORCHINDUCTOR_COMPILE_THREADS='1',RAYON_NUM_THREADS='8',**first_device())
    return env


def probe(py, key='', *, require_fla=False, target=None, work=None):
    _async_profiles.pop(str(py),None)
    _probed.pop(str(py), None)
    _backends.pop(str(py), None)
    mode = 'managed' if key else 'extras' if require_fla else 'existing'
    if target:
        mode,key='async',target
    masks = first_device()
    if target in ('cpu','mps'):
        masks.update(CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
    cmd = [str(py), '-I', '-B', '-X', 'utf8', str(ROOT/'gpu_check.py'), mode, key]
    try:
        # Only the desktop watcher reads stdin. Inheriting its open pipe can
        # block Windows Python startup even when the probe never reads stdin.
        scratch = work/'cache' if work else Path(tempfile.gettempdir())
        with workspace(scratch) as temp:
            env = worker_env(temp, scratch if work else Path(temp))
            env.update(masks)
            proc = subprocess.run(cmd, timeout=120, capture_output=True, stdin=subprocess.DEVNULL,
                                  creationflags=NO_WINDOW, cwd=temp, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return 'failed', 'Python environment failed to start'
    if proc.returncode == DRIVER_FAILED:
        return 'driver', ('Triton driver check failed. Check free space and write access '
                          'in your temp folder or try Async with FP32.')
    state = {0: 'ready', TORCH_ONLY: 'torch'}.get(proc.returncode, 'failed')
    if target and proc.returncode==43:
        state = 'fp32'
    output = proc.stderr if state == 'failed' else proc.stdout
    lines = output.decode('utf-8', 'replace').strip().splitlines()
    if state != 'failed':
        names = ('CUDA','ROCM','CPU','MPS') if target else ('CUDA','ROCM')
        if len(lines)>2 and lines[-3] in tuple('SENECA_BACKEND '+name for name in names):
            _backends[str(py)] = lines[-3].split()[1]
        if state=='fp32':
            backend = selected_backend(py)
            if backend not in names:
                return 'failed','Missing backend'
            _async_profiles[str(py)] = {'CPU':'torch-cpu','MPS':'torch-mps'}.get(backend,'torch-fp32')
        match = re.fullmatch(r'SENECA_DEVICE ([0-9a-f]{64}|-) ([0-9]{1,9})', lines[-2]) if len(lines)>1 else None
        digest, mib = match.groups() if match else (None, 0)
        _probed[str(py)] = (None if digest=='-' else digest, int(mib), state=='ready')
    return state, lines[-1][:260] if lines else 'GPU probe failed'


def async_profile(py):
    return _async_profiles.get(str(py))


def selected_backend(py):
    return _backends.get(str(py))


def selected_device(py):
    # A Torch fallback can be selected after other interpreters were checked.
    return _probed.get(str(py), (None, 0, False))


def cuda_profile(row):
    # nvidia-smi --query-gpu=driver_version,compute_cap on GPU 0
    match = re.fullmatch(r'(\d+)(?:\.\d+)+,\s*(\d+)\.\d+', row.strip())
    if not match:
        raise RuntimeError('Cannot identify the NVIDIA driver and compute capability. Check nvidia-smi.')
    driver, compute = map(int, match.groups())
    if compute < 8:
        raise RuntimeError('This test requires a GPU with native BF16 support.')
    if compute not in (8, 9, 10, 11, 12):
        raise RuntimeError('No verified PyTorch build for this GPU. Use a compatible CrowdGPT Full setup.')
    if driver >= 580:
        return 'cu130'
    if driver >= 560 and compute < 10:
        return 'cu126'
    raise RuntimeError('Automatic setup needs a newer NVIDIA driver. Update the driver or use CrowdGPT Full.')


def device():
    smi = shutil.which('nvidia-smi')
    if not WIN and not smi and Path('/usr/lib/wsl/lib/nvidia-smi').is_file():
        smi = '/usr/lib/wsl/lib/nvidia-smi'
    if smi:
        try:
            r = subprocess.run([smi, '-i', '0', '--query-gpu=driver_version,compute_cap',
                                '--format=csv,noheader,nounits'], capture_output=True, timeout=15,
                               stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
            if r.returncode == 0:
                return cuda_profile(r.stdout.decode('ascii', 'replace'))
        except (OSError, subprocess.TimeoutExpired):
            pass
    if not WIN and os.access('/dev/kfd', os.R_OK | os.W_OK):
        info = Path('/opt/rocm/.info/version')
        if info.is_file() and re.match(r'^7\.2(?:\.|$)', info.read_text().strip()):
            # KFD encodes gfx1100 as 110000, gfx1201 as 120001.
            for path in Path('/sys/class/kfd/kfd/topology/nodes').glob('*/properties'):
                if re.search(r'^gfx_target_version (?:90010|90402|90500|11000[0-2]|12000[01])$',
                             path.read_text(), re.M):
                    return 'rocm7.2'
        raise RuntimeError('Automatic AMD setup requires Linux with a supported ROCm 7.2 GPU. '
                           'For other configurations use CrowdGPT Full.')
    raise RuntimeError('No supported GPU driver detected. Check nvidia-smi or Linux ROCm device access. '
                       'On AMD Windows, use a working CrowdGPT Full installation.')


def profile():
    if (sys.platform not in ('win32','linux') or platform.machine().lower() not in ('amd64','x86_64')
            or sys.maxsize < 2**32 or sys.implementation.name != 'cpython'
            or not (3,11) <= sys.version_info[:2] <= (3,14)
            or sysconfig.get_config_var('Py_GIL_DISABLED')):
        raise RuntimeError('Automatic setup supports standard 64-bit x86 CPython 3.11–3.14 on Linux, WSL2 or Windows.')
    backend = device()
    if not WIN:
        name, version = platform.libc_ver()
        if name != 'glibc' or tuple(map(int,version.split('.')[:2])) < (2,28):
            raise RuntimeError('Automatic setup needs glibc 2.28 or newer.')
        if (not (shutil.which('gcc') or shutil.which('clang')) or
                not (Path(sysconfig.get_path('include')) / 'Python.h').is_file()):
            raise RuntimeError('Triton needs a C compiler and Python headers. On Ubuntu/WSL install '
                               'build-essential and the matching python3-dev package, then reopen START.')
    try:
        import venv
    except ImportError as exc:
        raise RuntimeError('Install the venv module for this Python version first.') from exc
    return f"{backend}/{'windows' if WIN else 'linux'}/cp3{sys.version_info.minor}"


def candidates(work):
    home = Path.home()
    install_dir = Path(os.environ['LOCALAPPDATA'])/'CrowdGPT' if WIN else home/'.local/share/crowdgpt'
    pointer = work/'runtime-4.1.txt'
    if pointer.is_file():
        name = pointer.read_text('ascii').strip()
        if re.fullmatch(r'runtime-[a-zA-Z0-9_-]+',name) and not (work/name).is_symlink():
            yield work/name/EXE
    yield work/'env'/EXE
    yield install_dir/'.venv'/EXE
    yield home/'.venvs/crowdgpt'/EXE
    yield Path(sys.executable)
    if shutil.which('python'):
        yield Path(shutil.which('python'))


def create_runtime(work, key, *, before=None):
    """Only point to a new runtime after the full install and GPU probe succeed."""
    target = Path(tempfile.mkdtemp(prefix='runtime-', dir=work))
    pointer = work/'runtime-4.1.txt'
    try:
        if before is None:
            py = install(target, key)
        else:
            py = install(target, key, baseline=True)
            state, reason = probe(py, work=work)
            if state != 'torch':
                raise RuntimeError('No valid Torch baseline. '+reason)
            before(py)
            install_packages(target, key, extras_only=True)
        state, reason = probe(py, key, work=work)
        if state == 'driver':
            raise TritonFailed(reason)
        if state != 'ready':
            raise RuntimeError('GPU check failed. '+reason)
        print(reason, flush=True)
        with tempfile.NamedTemporaryFile(dir=work, mode='w', delete=False) as marker:
            marker.write(target.name)
        os.replace(marker.name, pointer)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return py


def choose_async(work, target, *, install=None):
    """No implicit CPU workload or package installation on a different device."""
    if target=='auto' and sys.platform=='darwin':
        target='mps'
    if target not in ('auto','cpu','mps','fp32'):
        raise ValueError('Unknown Async device')
    fallback=None
    driver_error=None
    errors=[]
    runtimes = candidates(work) if target == 'auto' else (Path(sys.executable), *candidates(work))
    for py in dict.fromkeys(runtimes):
        if not py.is_file():
            continue
        state,message=probe(py,target=target,work=work)
        if state=='driver':
            driver_error=message
        if state=='ready' or (target!='auto' and state=='fp32'):
            print(message,flush=True)
            return py
        if state in ('fp32','torch') and (not fallback or (fallback[0]=='fp32' and state=='torch')):
            fallback=(state,py,message)
        if message not in errors:
            errors.append(message)
    if fallback:
        state,py,message=fallback
        print(message,flush=True)
        if state=='fp32':
            return py
        # Preserve the optional FLA installation offer for a native BF16 GPU.
    elif driver_error:
        raise TritonFailed(driver_error)
    elif target!='auto':
        raise RuntimeError('No matching Async runtime. See README.md. '+' / '.join(errors)[:360])
    return choose(work,install=install)


def choose(work, setup_only=False, *, install=None):
    """Prefer a complete installation, even if an earlier interpreter has Torch only."""
    _probed.clear()
    _backends.clear()
    reasons = []
    fallback = None
    driver_error = None
    print('Checking GPU, FLA and Triton...', flush=True)
    for py in dict.fromkeys(candidates(work)):
        if not py.is_file():
            continue
        state, message = probe(py, require_fla=setup_only, work=work)
        if state == 'driver':
            driver_error = message
        if state == 'ready':
            print(message, flush=True)
            return py
        if state == 'torch' and fallback is None and not setup_only:
            fallback = py
            print(message, flush=True)
        if message not in reasons:
            reasons.append(message)
    if driver_error and fallback is None:
        raise TritonFailed(driver_error)
    if fallback is None:
        print('No complete GPU environment found.')
        print(' / '.join(reasons)[:400], flush=True)
    else:
        print('Torch BF16 is available. The FLA comparison needs fla-core 0.6.2 and compatible Triton.')
    try:
        selected = offer_setup(work, fallback is not None, install)
    except InterruptedError:
        raise
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        if fallback is None:
            raise
        print('Optional setup unavailable:', str(exc)[:280])
        selected = None
    if selected is not None:
        return selected
    if fallback is not None:
        print('Continuing with Torch BF16. FLA will be skipped.', flush=True)
    else:
        print('Setup skipped. No study registration or upload.')
    return fallback


def offer_setup(work, can_continue, install=None, *, before=None):
    # The desktop supplies a per-run choice. Its stdin is the cancellation pipe.
    if install is False:
        return None
    key = profile()
    minimum = 32 if key.startswith('rocm') else 22
    if shutil.disk_usage(work).free < minimum*2**30:
        raise RuntimeError(f'Allow {minimum} GiB free on the SENECA cache drive for setup and testing.')
    if callable(install) and not install(can_continue, minimum):
        return None
    print('Optional setup |', key, '| allow', minimum, 'GiB free for setup and testing')
    print('Download several GB of binary packages from PyTorch and PyPI, including')
    print('GPU PyTorch, bitsandbytes, Triton and FLA. Create a private environment under', work)
    print('Your drivers, system Python and CrowdGPT stay unchanged.')
    skip = 'continue with Torch' if can_continue else 'skip setup and exit'
    if install is None and input(f'Install now? Y to install, Enter to {skip} [y/N] ').strip().lower() not in ('y', 'yes'):
        return None
    print('Installing packages. Large downloads can take several minutes.', flush=True)
    try:
        if before is not None:
            return create_runtime(work, key, before=before)
        return create_runtime(work, key)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError('Dependency setup failed. Check the connection, disk space and messages above. '
                           'Reopen START to retry or use CrowdGPT Full.') from exc
