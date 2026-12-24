"""Offline dependency setup and consent checks. No registration, network or GPU."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

KIT = Path(__file__).resolve().parents[1] / 'scripts' / 'crowd_lab'


@pytest.fixture
def env(monkeypatch, tmp_path):
    modules = ('protocol','profiles','study','live_view','setup_env','start','transfer','session',
               'online','benchmark','build_release','desktop','full_client','full_wire')
    saved = {k: sys.modules.pop(k) for k in modules if k in sys.modules}
    monkeypatch.setattr(sys, 'path', [str(KIT), str(KIT / 'kit'), *sys.path])
    try:
        s = importlib.import_module('setup_env')
        launcher = importlib.import_module('start')
        monkeypatch.setattr(launcher, 'WORK', tmp_path)
        monkeypatch.setattr(launcher, 'FOLDER', tmp_path / 'study' / 'beta4')
        monkeypatch.setattr(launcher, 'check_kit', lambda: None)
        for name in ('call', 'reserve', 'upload', 'run'):
            monkeypatch.setattr(launcher, name, lambda *a, **k: pytest.fail('study contacted'))
        monkeypatch.setattr(s.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('network'))
        yield s, launcher
    finally:
        for k in modules:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def test_pinned_gpu_wheels(env):
    s, _ = env
    wheels = json.loads((KIT / 'kit/wheels.json').read_text())
    for minor in (11, 12, 13, 14):
        for os_name in ('linux', 'windows'):
            for tag in ('cu126', 'cu130', 'rocm7.2'):
                if os_name == 'windows' and tag.startswith('rocm'):
                    continue
                key = f'{tag}/{os_name}/cp3{minor}'
                for url in wheels[key].values():
                    assert url.startswith('https://download.pytorch.org/whl/')
                    assert f'cp3{minor}-cp3{minor}-' in url
                    assert len(bytes.fromhex(url.split('#sha256=')[1])) == 32
                pins = s.packages(key)
                assert any(f'torch-2.14.1%2B{tag}-' in name for name in pins)
                assert 'fla-core==0.6.2' in pins and 'bitsandbytes==0.50.2' in pins
                assert sum('triton' in name for name in pins) == 1
                assert ('triton-windows==3.9.0.post30' in pins) == (os_name == 'windows')


@pytest.mark.parametrize('row,expected', [('580.65.01, 12.0', 'cu130'), ('566.03, 8.6','cu126'),
                                           ('559.1, 8.0', None), ('576.1, 12.0', None),
                                           ('580.1, 7.5', None), ('unknown', None)])
def test_cuda_selection(env, row, expected):
    s, _ = env
    if expected:
        assert s.cuda_profile(row) == expected
    else:
        with pytest.raises(RuntimeError):
            s.cuda_profile(row)


@pytest.mark.parametrize('flag', ['--results', '--check'])
def test_offline_modes_do_not_probe(env, monkeypatch, flag):
    s, main = env
    monkeypatch.setattr(main, 'choose', lambda *a: pytest.fail('unexpected setup'))
    monkeypatch.setattr(sys, 'argv', ['start.py', flag])
    main.main()
    assert not main.FOLDER.exists()


def test_setup_only_does_not_join(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(sys, 'argv', ['start.py', '--setup'])
    calls = []
    monkeypatch.setattr(main, 'choose', lambda w, setup_only: calls.append((w, setup_only)) or 'ok')
    main.main()
    assert calls == [(main.WORK, True)]


def test_reuse_existing_without_setup_or_install(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(s, 'candidates', lambda w: [Path(sys.executable)])
    monkeypatch.setattr(s, 'probe', lambda py, require_fla: (not require_fla, 'GPU ready'))
    monkeypatch.setattr(s, 'profile', lambda: pytest.fail('unnecessary setup'))
    assert s.choose(main.WORK) == Path(sys.executable)


def test_normal_start_explicit_consent_then_decline(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(sys, 'argv', ['start.py'])
    monkeypatch.setattr(s, 'candidates', lambda w: [])
    monkeypatch.setattr(s, 'profile', lambda: 'cu130/windows/cp312')
    monkeypatch.setattr(s.shutil, 'disk_usage', lambda w: SimpleNamespace(free=100*2**30))
    monkeypatch.setattr(s, 'install', lambda *a: pytest.fail('did not consent'))
    replies = iter(['y', ''])
    monkeypatch.setattr('builtins.input', lambda prompt: next(replies))
    main.main()
    assert not list(main.WORK.glob('runtime-*'))
    assert next(replies, None) is None


def test_low_disk_and_unsupported_platform_stop_early(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(s, 'candidates', lambda w: [])
    monkeypatch.setattr(s.platform, 'machine', lambda: 'arm64')
    with pytest.raises(RuntimeError, match='CPython'):
        s.choose(main.WORK)
    monkeypatch.setattr(s, 'profile', lambda: 'rocm7.2/linux/cp312')
    monkeypatch.setattr(s.shutil, 'disk_usage', lambda w: SimpleNamespace(free=5*2**30))
    with pytest.raises(RuntimeError, match='GiB'):
        s.choose(main.WORK)


def test_bad_pip_digest_never_runs_installer(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(s.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'invalid'))
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('untrusted pip ran'))
    with pytest.raises(RuntimeError, match='verification'):
        s.create_runtime(main.WORK, 'cu130/linux/cp312')
    assert not list(main.WORK.iterdir())


def test_failed_gpu_check_preserves_prior_runtime(env, monkeypatch):
    s, main = env
    pointer = main.WORK / 'runtime-4.1.txt'
    pointer.write_text('runtime-prior')
    monkeypatch.setattr(s, 'install', lambda target, key: target / s.EXE)
    monkeypatch.setattr(s, 'probe', lambda *a: (False, 'driver'))
    with pytest.raises(RuntimeError, match='driver'):
        s.create_runtime(main.WORK, 'cu130/linux/cp312')
    assert list(main.WORK.iterdir()) == [pointer]
    assert pointer.read_text() == 'runtime-prior'


def test_opt_in_and_reuse(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(s, 'profile', lambda: 'cu130/windows/cp312')
    monkeypatch.setattr(s.shutil, 'disk_usage', lambda w: SimpleNamespace(free=100*2**30))
    monkeypatch.setattr('builtins.input', lambda prompt: 'yes')
    def fake_install(target, key):
        assert target.parent == main.WORK and not list(target.iterdir())
        py = target / s.EXE
        py.parent.mkdir()
        py.touch()
        return py
    monkeypatch.setattr(s, 'install', fake_install)
    monkeypatch.setattr(s, 'probe', lambda py, *a, **k: (main.WORK in py.parents, 'checked'))
    selected = s.choose(main.WORK)
    assert selected.is_file()
    assert next(s.candidates(main.WORK)) == selected
    assert s.choose(main.WORK, setup_only=True) == selected


def test_release_includes_setup_and_wheel_manifest(env, monkeypatch, tmp_path):
    build = importlib.import_module('build_release')
    # Stand in for the two upstream blobs, with the same git cat-file protocol.
    monkeypatch.setattr(build.subprocess, 'check_output', lambda *a: b'LICENSE\nclient.py\n')
    blobs = b'0 blob 1\na\n1 blob 1\nb\n'
    monkeypatch.setattr(build.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(communicate=lambda data:(blobs,b''), returncode=0))
    path = tmp_path / 'lab.zip'
    build.build(tmp_path, path)
    with zipfile.ZipFile(path) as z:
        assert b'--setup' in z.read('SENECA-Lab/START.cmd')
        checks = z.read('SENECA-Lab/kit/SHA256SUMS').decode()
        for name in ('setup_env.py', 'wheels.json'):
            assert hashlib.sha256(z.read('SENECA-Lab/kit/'+name)).hexdigest()+'  '+name in checks

def test_first_device_respects_existing_masks(env, monkeypatch):
    s, _ = env
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,0')
    monkeypatch.setenv('HIP_VISIBLE_DEVICES', '')
    assert s.first_device() == dict(CUDA_VISIBLE_DEVICES='2', HIP_VISIBLE_DEVICES='')


@pytest.mark.parametrize('mode', ['speed', 'reference', 'controls', 'all'])
def test_desktop_sharing_boundaries(mode, env, monkeypatch):
    _, app = env
    desktop = importlib.import_module('desktop')
    benchmark = importlib.import_module('benchmark')
    launches, posts, events = [], [], []
    def launch(exe, data, dest, cache, n, *, case, relay, check):
        dest.mkdir(exist_ok=True)
        launches.append(n)
        if relay:
            (dest/'exchange.json').write_text('{"lag":1,"weight":0.97}', 'ascii')
        return dict(status='ok',tok_s=3456,ce=4.2,peak_mib=10240)
    def calibrate(root, launch):
        launch(root/'probe',16,'torch-tuned')
        return dict(selected='torch-tuned')
    def send(*args):
        posts.append('trials')
    def upload(ticket, path):
        posts.append('reference')
        return dict(state='queued',sha256='a'*64)
    def opt(work, *, install):
        assert install is False
        return sys.executable
    monkeypatch.setattr(app, 'choose', opt)
    monkeypatch.setattr(app, 'prepare_windows', lambda exe: None)
    monkeypatch.setattr(app, 'verify_windows', lambda path: None)
    monkeypatch.setattr(app, 'checkpoint', lambda: app.WORK)
    monkeypatch.setattr(app, 'verify', lambda path: None)
    monkeypatch.setattr(app, 'invoke', launch)
    monkeypatch.setattr(desktop.shutil,'disk_usage',lambda d:SimpleNamespace(free=20*2**30))
    monkeypatch.setattr(desktop,'event',lambda name,**kw:events.append(name))
    monkeypatch.setattr(benchmark, 'calibrate', calibrate)
    monkeypatch.setattr(benchmark, 'send', send)
    monkeypatch.setattr(benchmark, 'Relay', lambda *args:SimpleNamespace(done=True))
    if mode!='speed':
        monkeypatch.setattr(app, 'call', lambda action: dict(assignment=app.PLAN,beta4=app.LAB))
        monkeypatch.setattr(app, 'reserve', lambda path: ('ticket',dict(state='waiting')))
        monkeypatch.setattr(app, 'package', lambda root: root)
        monkeypatch.setattr(app, 'upload', upload)
    desktop.execute(app,mode,False,lambda:None)
    assert launches == [16]+([8]*3 if mode in ('controls','all') else [])+(
        [24,600] if mode in ('reference','all') else [])
    assert posts == ([] if mode=='speed' else ['trials'])+(
        ['reference'] if mode in ('all','reference') else [])
    assert events[-1]=='done' and events.count('result')==len(launches)
    if mode in ('reference','all'):
        desktop.execute(app,mode,False,lambda:None)
        assert events[-1]=='saved' and posts.count('reference')==1


def test_pilot_uses_study_transport_headers(env, monkeypatch):
    from seneca import full_wire
    monkeypatch.setitem(sys.modules, 'full_wire', full_wire)
    pilot = importlib.import_module('full_client')
    def send(req, timeout):
        assert req.get_header('User-agent')=='SENECA-Lab/1.0'
        assert req.get_header('X-seneca-study')==pilot.RUN
        assert req.get_header('Authorization') is None
        return io.BytesIO(b'{"version":0}')
    monkeypatch.setattr(pilot.urllib.request, 'build_opener', lambda *args:SimpleNamespace(open=send))
    assert pilot.request('study')==dict(version=0)


def test_desktop_cancel_before_setup(env,monkeypatch):
    _, app = env
    desktop = importlib.import_module('desktop')
    monkeypatch.setattr(app,'choose',lambda *a,**kw:pytest.fail('setup'))
    def check():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        desktop.execute(app,'all',True,check)
