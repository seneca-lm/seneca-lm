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
    modules = ('protocol','profiles','study','live_view','gpu_check','setup_env','start','transfer','session',
               'online','benchmark','build_release','desktop','full_client','full_wire')
    saved = {k: sys.modules.pop(k) for k in modules if k in sys.modules}
    monkeypatch.setattr(sys, 'path', [str(KIT), str(KIT / 'kit'), *sys.path])
    try:
        s = importlib.import_module('setup_env')
        launcher = importlib.import_module('start')
        monkeypatch.setattr(launcher, 'WORK', tmp_path)
        monkeypatch.setattr(launcher, 'FOLDER', tmp_path / 'study' / 'beta4')
        monkeypatch.setattr(launcher, 'shared_folder', lambda:tmp_path / 'study' / 'beta4')
        monkeypatch.setattr(launcher, 'check_kit', lambda: None)
        for name in ('call', 'reserve', 'upload', 'run'):
            monkeypatch.setattr(launcher, name, lambda *a, **k: pytest.fail('study contacted'))
        monkeypatch.setattr(s.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('network'))
        yield s, launcher
    finally:
        for k in modules:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


@pytest.mark.parametrize('answer,expected',[('',False),('n',False),('ok',False),('Y',False),('yes',False),('PUBLIC',True),('public',True)])
def test_public_summary_is_optional(env,monkeypatch,answer,expected):
    _,launcher=env
    monkeypatch.setattr('builtins.input',lambda msg:answer)
    assert launcher.ask_public() is expected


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
    monkeypatch.setattr(s, 'probe', lambda py, require_fla, work: ('ready', 'GPU ready'))
    monkeypatch.setattr(s, 'profile', lambda: pytest.fail('unnecessary setup'))
    assert s.choose(main.WORK) == Path(sys.executable)


def test_normal_start_explicit_consent_then_decline(env, monkeypatch):
    s, main = env
    monkeypatch.setattr(sys, 'argv', ['start.py'])
    monkeypatch.setattr(s, 'candidates', lambda w: [])
    monkeypatch.setattr(s, 'profile', lambda: 'cu130/windows/cp312')
    monkeypatch.setattr(s.shutil, 'disk_usage', lambda w: SimpleNamespace(free=100*2**30))
    monkeypatch.setattr(s, 'install', lambda *a: pytest.fail('did not consent'))
    replies = iter(['y', '', ''])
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
    monkeypatch.setattr(s, 'probe', lambda *a, **k: ('torch', 'driver'))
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
    monkeypatch.setattr(s, 'probe', lambda py, *a, **k: ('ready' if main.WORK in py.parents else 'failed', 'checked'))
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
        for action in ('tune','live-compare','spk3-check'):
            assert ('--'+action).encode() in z.read('SENECA-Lab/START.cmd')
            assert ('--'+action).encode() in z.read('SENECA-Lab/'+action.upper()+'.cmd')
        checks = z.read('SENECA-Lab/kit/SHA256SUMS').decode()
        for name in ('gpu_check.py', 'setup_env.py', 'wheels.json','placement_test.py','telemetry.py',
                     'src/client.py','reference449/client.py'):
            assert hashlib.sha256(z.read('SENECA-Lab/kit/'+name)).hexdigest()+'  '+name in checks


def test_local_spk3_check_is_private_and_fla_only(env,tmp_path,monkeypatch):
    _,app=env
    import transfer
    monkeypatch.setattr(app,'BASE',tmp_path)
    monkeypatch.setattr(app,'choose',lambda work:'test')
    monkeypatch.setattr(app.shutil,'disk_usage',lambda _:SimpleNamespace(free=20*2**30))
    monkeypatch.setattr(app,'checkpoint',lambda:tmp_path)
    for key in ('prepare_windows','verify_windows','verify'):
        monkeypatch.setattr(app,key,lambda _:None)
    calls=[]
    def fake(exe,data,path,scratch,n,case):
        calls.append((n,case))
        path.mkdir()
        (path/'run.log').write_text('private log')
        (path/'packet.gz').write_bytes(b'test')
        meta=dict.fromkeys(transfer.MEASUREMENTS,0)
        meta.update(client=transfer.RELEASE,run=transfer.RUN,n=n,status='ok',packet_bytes=4,
                    gzip_sha256=hashlib.sha256(b'test').hexdigest())
        (path/'result.json').write_text(json.dumps(meta))
    monkeypatch.setattr(app,'invoke',fake)
    monkeypatch.setattr(sys,'argv',['start.py','--spk3-check'])
    monkeypatch.setattr('builtins.input',lambda _:'')
    app.main()
    assert not calls
    monkeypatch.setattr('builtins.input',lambda _:'y')
    app.main()
    assert calls==[(24,'fla-tuned')]
    archive,=tmp_path.glob('SPK3-*/SENECA-455-SPK3.zip')
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist())==['24.gz','24.json']
        assert json.loads(z.read('24.json'))['client']==transfer.RELEASE
        assert z.read('24.gz')==b'test'


@pytest.mark.parametrize('arch,version,fla,ok,detail', [
    (8,'3.3.0','0.6.2',True,'imports passed'),
    (8,'3.2.9','0.6.2',False,'3.3.0'),
    (8,'3.9.0.post30','0.5.2',False,'0.5.2'),
    (8,None,None,False,'triton missing'),
    (8,'3.9.0.post30',None,False,'fla-core missing'),
    (8,'3.9.0.post30','0.6.2',True,'3.9.0.post30'),
    (12,'3.7.0+cu130','0.6.2',False,'3.7.1'),
    (12,'3.7.1','0.6.2',True,'imports passed'),
    (12,'3.7+cu130','0.6.2',False,'3.7.1'),
    ('hip','3.5.1+rocm7.2.3','0.6.2',True,'imports passed'),
])
def test_acceleration_versions(env, monkeypatch, arch, version, fla, ok, detail):
    g = importlib.import_module('gpu_check')
    def metadata(name):
        assert name=='fla-core'
        if fla is None:
            raise g.importlib.metadata.PackageNotFoundError(name)
        return fla
    monkeypatch.setattr(g.importlib.metadata,'version',metadata)
    monkeypatch.setitem(sys.modules,'triton',SimpleNamespace(__version__=version) if version else None)
    calls = []
    driver = SimpleNamespace(active=SimpleNamespace(
        get_current_target=lambda: SimpleNamespace(backend='hip' if arch=='hip' else 'cuda'),
        utils=SimpleNamespace(get_device_properties=calls.append)))
    monkeypatch.setitem(sys.modules,'triton.runtime',SimpleNamespace(driver=driver))
    monkeypatch.setitem(sys.modules,'fla.ops.gated_delta_rule',SimpleNamespace(chunk_gated_delta_rule=lambda: None))
    torch = SimpleNamespace(version=SimpleNamespace(hip=arch=='hip'),
                            cuda=SimpleNamespace(get_device_capability=lambda i:(arch,0)))
    result, reason = g.check_acceleration(torch)
    assert calls == ([0] if ok and arch!='hip' else [])
    assert result is ok and detail in reason
    assert (fla or 'fla-core missing') in reason
    assert (version or 'triton missing') in reason
    if ok:
        monkeypatch.setitem(sys.modules,'fla.ops.gated_delta_rule',None)
        assert 'fla import failed' in g.check_acceleration(torch)[1]
        def broken():
            raise OSError('tcc could not create cuda_utils.def')
        driver.active.get_current_target = broken
        with pytest.raises(g.DriverError):
            g.check_acceleration(torch)


def test_prefer_fla_in_later_environment(env, monkeypatch):
    s, main = env
    other = main.WORK/'other'
    other.touch()
    monkeypatch.setattr(s, 'candidates', lambda w: [Path(sys.executable),other])
    monkeypatch.setattr(s, 'probe', lambda py, **k: ('ready' if py==other else 'torch', 'check'))
    monkeypatch.setattr(s, 'offer_setup', lambda *a:pytest.fail('not needed'))
    assert s.choose(main.WORK)==other


@pytest.mark.parametrize('mode',['decline','accept','unsupported','low_disk','install_failed','setup_only'])
def test_torch_only_setup(env,monkeypatch,mode,capsys):
    s, main = env
    original=Path(sys.executable)
    target=main.WORK/'runtime-example'/s.EXE
    monkeypatch.setattr(s,'candidates',lambda w:[original])
    monkeypatch.setattr(s,'probe',lambda *a,**k:('torch','fla-core missing'))
    def profile():
        if mode=='unsupported':
            raise RuntimeError('unsupported system')
        return 'cu130/windows/cp312'
    monkeypatch.setattr(s,'profile',profile)
    monkeypatch.setattr(s.shutil,'disk_usage',lambda w:SimpleNamespace(free=(10 if mode=='low_disk' else 40)*2**30))
    asked=[]
    def create(*a):
        assert mode in ('accept','install_failed')
        if mode=='install_failed':
            raise subprocess.CalledProcessError(1,'pip')
        return target
    monkeypatch.setattr(s,'create_runtime',create)
    monkeypatch.setattr('builtins.input',lambda msg:asked.append(msg) or ('y' if mode in ('accept','install_failed') else ''))
    result=s.choose(main.WORK,setup_only=mode=='setup_only')
    assert result=={'accept':target,'setup_only':None}.get(mode,original)
    assert len(asked)==(0 if mode in ('unsupported','low_disk') else 1)
    out=capsys.readouterr().out
    assert 'fla-core missing' in out
    assert ('Continuing with Torch' in out)==(result==original)


def test_start_checks_after_consent_only(env,monkeypatch):
    s, main = env
    monkeypatch.setattr(sys,'argv',['start.py'])
    probes=[]
    monkeypatch.setattr(s,'candidates',lambda w:[Path(sys.executable)])
    monkeypatch.setattr(s,'probe',lambda *a,**k:probes.append(1) or ('torch','No FLA'))
    monkeypatch.setattr(s,'offer_setup',lambda *a:pytest.fail('no installation before consent'))
    monkeypatch.setattr('builtins.input',lambda msg:'')
    main.main()
    assert not probes
    main.FOLDER.mkdir(parents=True)
    (main.FOLDER/'received.txt').write_text('done')
    main.main()
    assert not probes


def test_start_selects_torch_after_declining_extra_download(env,monkeypatch):
    s, main = env
    monkeypatch.setattr(sys,'argv',['start.py'])
    replies=iter(['y','',''])
    monkeypatch.setattr('builtins.input',lambda msg:next(replies))
    monkeypatch.setattr(s,'candidates',lambda w:[Path(sys.executable)])
    monkeypatch.setattr(subprocess,'run',lambda *a,**k:SimpleNamespace(
        returncode=s.TORCH_ONLY,stdout=b'GPU: RTX 3090 | fla-core missing',stderr=b''))
    monkeypatch.setattr(s,'profile',lambda:'cu130/windows/cp312')
    monkeypatch.setattr(s.shutil,'disk_usage',lambda w:SimpleNamespace(free=28*2**30))
    monkeypatch.setattr(s,'install',lambda *a:pytest.fail('no consent to download'))
    monkeypatch.setattr(main,'call',lambda *a:dict(assignment=main.PLAN,beta4=main.LAB))
    monkeypatch.setattr(main,'reserve',lambda *a:('ticket',dict(state='waiting')))
    seen=[]
    def capture(py):
        seen.append(py)
        raise RuntimeError('end test before training')
    monkeypatch.setattr(main,'prepare_windows',capture)
    with pytest.raises(RuntimeError,match='end test'):
        main.main()
    assert seen==[Path(sys.executable)] and next(replies,None) is None


@pytest.mark.parametrize("consent", [False, True])
def test_desktop_setup_never_prompts_or_installs_without_permission(env, monkeypatch, consent):
    s, app = env
    py = Path(sys.executable)
    target = app.WORK / 'runtime-example' / s.EXE
    installed = []
    monkeypatch.setattr(s, 'candidates', lambda w: [py])
    monkeypatch.setattr(s, 'probe', lambda *a, **k: ('torch', 'FLA unavailable'))
    monkeypatch.setattr(s, 'profile', lambda: 'cu130/windows/cp312')
    monkeypatch.setattr(s.shutil, 'disk_usage', lambda w: SimpleNamespace(free=40*2**30))
    monkeypatch.setattr(s, 'create_runtime', lambda *a: installed.append(True) or target)
    monkeypatch.setattr('builtins.input', lambda *a: pytest.fail('read cancellation pipe'))
    assert s.choose(app.WORK, install=consent) == (target if consent else py)
    assert len(installed) == int(consent)


def test_probe_finishes_while_desktop_cancel_pipe_stays_open(tmp_path):
    # Exercise a real nested Python process without importing any GPU libraries.
    (tmp_path/'gpu_check.py').write_text(
        "import sys\nassert sys.stdin.buffer.read(1) == b''\nprint('ready')\n", encoding='ascii')
    code = """
import sys, threading
from pathlib import Path
sys.path[:0] = [sys.argv[1], str(Path(sys.argv[1])/'kit')]
import desktop, setup_env
setup_env.ROOT = Path(sys.argv[2])
cancel = threading.Event()
threading.Thread(target=desktop.watch_parent, args=(cancel,), daemon=True).start()
assert setup_env.probe(Path(sys.executable)) == ('ready', 'ready')
assert not cancel.is_set()
"""
    with subprocess.Popen([sys.executable,'-I','-B','-c',code,str(KIT),str(tmp_path)],
                          stdin=subprocess.PIPE) as parent:
        try:
            assert parent.wait(timeout=12) == 0
        finally:
            parent.stdin.close()
            if parent.poll() is None:
                try:
                    parent.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    parent.kill()


def test_first_device_respects_existing_masks(env, monkeypatch):
    s, _ = env
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,0')
    monkeypatch.setenv('HIP_VISIBLE_DEVICES', '')
    assert s.first_device() == dict(CUDA_VISIBLE_DEVICES='2', HIP_VISIBLE_DEVICES='')


def test_windows_worker_and_probe_share_cache_not_temp(env,monkeypatch,tmp_path):
    setup,app=env
    work=tmp_path/'SenecaF17'
    scratch=work/'cache'
    temp=tmp_path/'system temp'
    temp.mkdir()
    monkeypatch.setenv('TEMP',str(temp))
    monkeypatch.setattr(setup,'WIN',True)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','1')
    monkeypatch.setenv('HF_TOKEN','private')
    monkeypatch.setattr(setup,'ROOT',tmp_path)
    (tmp_path/'gpu_check.py').write_text("""
import os
from pathlib import Path
wd = Path.cwd()
assert wd.parent.name == 'system temp'
assert all(Path(os.environ[k]) == wd for k in ('TEMP','TMP','TMPDIR','HOME'))
assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and 'HF_TOKEN' not in os.environ
cache=Path(os.environ['TRITON_CACHE_DIR'])
assert cache.parent.parent.name=='SenecaF17'
cache.mkdir(exist_ok=True)
(cache/'driver').touch()
raise SystemExit(44)
""",encoding='ascii')
    assert setup.probe(Path(sys.executable),work=work)[0]=='driver'
    assert not list(temp.iterdir())
    with setup.workspace(scratch) as wd:
        e=setup.worker_env(wd,scratch)
        assert Path(wd).parent==temp and Path(wd).name.startswith('sl-')
        assert (Path(e['TRITON_CACHE_DIR'])/'driver').is_file()
        assert Path(e['TORCHINDUCTOR_CACHE_DIR'])==scratch/'inductor'
        assert all(e[k]==wd for k in ('TMP','TMPDIR','TEMP','HOME'))
    assert not list(temp.iterdir())


@pytest.mark.parametrize('corrupt',[False,True])
def test_cross_volume_packets_are_published_atomically(env,monkeypatch,tmp_path,corrupt):
    session=importlib.import_module('session')
    source,target=tmp_path/'journal.bin',tmp_path/'packet.bin'
    source.write_bytes(b'complete update')
    original=Path.replace
    def move(self,to):
        if self==source:
            raise OSError(session.errno.EXDEV,'different drive')
        return original(self,to)
    monkeypatch.setattr(Path,'replace',move)
    if corrupt:
        monkeypatch.setattr(session.shutil,'copyfile',lambda src,part:part.write_bytes(b'partial'))
        with pytest.raises(OSError,match='verification'):
            session.publish_packet(source,target)
        assert not target.exists()
    else:
        session.publish_packet(source,target)
        assert target.read_bytes()==source.read_bytes()
    assert not target.with_suffix('.part').exists()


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


@pytest.mark.parametrize('fallback,choice',[(True,b'n'),(True,b'y'),(False,b'n'),(False,b'y')])
def test_desktop_offer_after_probe(env,monkeypatch,fallback,choice):
    import queue
    s, app = env
    desktop = importlib.import_module('desktop')
    replies = queue.Queue()
    replies.put(choice)
    events = []
    monkeypatch.setattr(desktop,'event',lambda name,**kw:events.append((name,kw)))
    py = Path(sys.executable)
    monkeypatch.setattr(s,'candidates',lambda w:[py])
    monkeypatch.setattr(s,'probe',lambda *a,**kw:('torch' if fallback else 'failed','unused'))
    monkeypatch.setattr(s,'profile',lambda:'cu130/windows/cp312')
    monkeypatch.setattr(s.shutil,'disk_usage',lambda w:SimpleNamespace(free=50*2**30))
    installed = []
    monkeypatch.setattr(s,'create_runtime',lambda *a:installed.append(True) or 'isolated')
    def offer(can_continue, minimum):
        return desktop.ask(replies,lambda:None,can_continue,minimum)
    if not fallback and choice==b'n':
        with pytest.raises(InterruptedError):
            s.choose(app.WORK,install=offer)
    else:
        assert s.choose(app.WORK,install=offer)==('isolated' if choice==b'y' else py)
    assert events[0]==('offer',dict(phase='torch' if fallback else 'required',space=22))
    assert bool(installed)==(choice==b'y')


def test_refresh_never_enrolls_or_uses_gpu(env,monkeypatch):
    _, app = env
    desktop = importlib.import_module('desktop')
    events = []
    monkeypatch.setattr(desktop,'event',lambda name,**kw:events.append((name,kw)))
    monkeypatch.setattr(app,'choose',lambda *a,**kw:pytest.fail('setup'))
    monkeypatch.setattr(app,'reserve',lambda *a:pytest.fail('enrollment'))
    def receipt(action,ticket):
        assert action=='receipt' and ticket=='x'*43
        return dict(replays=[dict(state='checked',cosine=.999),dict(state='waiting'),dict(state='failed')])
    monkeypatch.setattr(app,'call',receipt)
    desktop.execute(app,'receipt',False,lambda:None)
    assert events[0][0]=='checks_unavailable'
    (app.FOLDER/'desktop-async'/'session.token').write_text('x'*43,'ascii')
    desktop.execute(app,'receipt',False,lambda:None)
    assert events[-2]==('checks',dict(total=3,steps=1,pending=1,failed=1,cosine=.999))


def test_desktop_replay_header_only_on_opted_in_deltas(env,monkeypatch):
    online = importlib.import_module('online')
    sent = []
    def capture(req,timeout):
        response = io.BytesIO(bytes(2*online.SIZE if '/delta/' in req.full_url else online.SIZE))
        response.headers = {}
        sent.append(req.get_header('X-seneca-replay'))
        return response
    monkeypatch.setattr(online.urllib.request,'build_opener',lambda *a:SimpleNamespace(open=capture))
    relay = online.Relay('ticket',None,0)
    relay.request('delta')
    relay.request_replay = True
    relay.request('base')
    relay.request('delta')
    assert sent==[None,None,'controls-v1']


def test_new_async_run_keeps_old_receipt_if_enrollment_fails(env,monkeypatch):
    _, app = env
    desktop = importlib.import_module('desktop')
    root = app.FOLDER/'desktop-async'
    root.mkdir(parents=True)
    (root/'finished').touch()
    (root/'session.token').write_text('x'*43)
    monkeypatch.setattr(app,'choose',lambda *a,**kw:sys.executable)
    monkeypatch.setattr(app,'call',lambda *a:dict(assignment=app.PLAN,beta4=app.LAB))
    monkeypatch.setattr(app,'prepare_windows',lambda *a:None)
    monkeypatch.setattr(app,'verify_windows',lambda *a:None)
    monkeypatch.setattr(app,'checkpoint',lambda:app.WORK)
    monkeypatch.setattr(app,'verify',lambda *a:None)
    monkeypatch.setattr(desktop.shutil,'disk_usage',lambda d:SimpleNamespace(free=20*2**30))
    def reject(where):
        assert where!=root
        raise desktop.Nope('full')
    monkeypatch.setattr(app,'reserve',reject)
    with pytest.raises(desktop.Nope,match='full'):
        desktop.execute(app,'controls',False,lambda:None)
    assert (root/'session.token').read_text()=='x'*43
    assert (root/'finished').is_file()


def test_desktop_full_receipt_without_enrollment_or_gpu(env, monkeypatch):
    from seneca import full_wire
    monkeypatch.setitem(sys.modules, 'full_wire', full_wire)
    import desktop
    import full_client
    _, app = env
    events = []
    monkeypatch.setattr(desktop, 'event', lambda name, **data: events.append((name, data)))
    monkeypatch.setattr(app, 'choose', lambda *a, **k: pytest.fail('GPU preparation'))
    root = app.FOLDER / 'full-study'
    root.mkdir(parents=True)
    (root / 'session.token').write_text('a' * 43)
    metrics = {k: dict(cosine=.98, ratio=1.1) for k in ('controls','sparse','engram','spk3','all')}
    checks = [dict(turn=0,state='accepted',lag=1,metrics=metrics),
              dict(turn=1,state='rejected',lag=None,metrics={**metrics,'controls':dict(cosine=-1.,ratio=1.5)}),
              dict(turn=2,state='running')]
    def request(path, ticket):
        assert path == 'legacy-receipt' and ticket == 'a' * 43
        return dict(checks=checks)
    monkeypatch.setattr(full_client, 'request', request)
    desktop.execute(app, 'pilot_receipt', 'ask', lambda: None)
    assert events == [('full_checks',dict(total=3,accepted=1,rejected=1,pending=1,failed=0,
                                           delayed=1,cosine=-1.,ratio=1.5)), ('done', {})]
    checks[0]['metrics']['all']['cosine'] = float('nan')
    desktop.execute(app, 'pilot_receipt', 'ask', lambda: None)
    assert events[-2:] == [('checks_unavailable', {}), ('done', {})]
