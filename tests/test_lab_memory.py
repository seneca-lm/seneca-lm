"""CPU-only tests for the standalone 4.7 launcher and its reference fallback."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

ROOT=Path(__file__).resolve().parents[1]/'scripts/crowd_lab'


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'kit'))
    monkeypatch.syspath_prepend(str(ROOT))
    names=('placement_test','tune','protocol','profiles','telemetry','session','benchmark','online',
           'live_view','study','transfer','setup_env','start','full_client','desktop','full_wire','full_gpu',
           'async_profile','async_run')
    previous={k:sys.modules.pop(k) for k in names if k in sys.modules}
    try:
        yield SimpleNamespace(**{k:importlib.import_module(k) for k in names[:4]+('telemetry','benchmark','start')})
    finally:
        for k in names:
            sys.modules.pop(k,None)
        sys.modules.update(previous)


def probe(**changes):
    values=dict(status='ok',gpu='RTX4060',steps=32,backend='CUDA',capacity_mib=7831,budget_mib=5939,
                resident=6,head=False,offload=False,serial=True,chunk=64,peak_mib=3926,ckpt=28,
                kernel='fla',precision='bf16',input_sha256='fixed',torch='2.14',bits='0.5',
                triton='3.9',fla='0.6.2',attention='sdpa',loss_ckpt=True,compiled=False,
                tok_s=1100,window_s=[59,60,59],window_ce=[4.2,4.1,4.0],ce=4.1,
                placement_case='fla-tuned',pair='never-store-this')
    return {**values,**changes}


def test_serial_planning_and_actual_head_and_loss_tile(lab):
    plan=lab.placement_test
    assert plan.fixed_mib(True,64,False)<plan.fixed_mib(False,64,False)
    assert plan.fixed_mib(True,64,False)<plan.fixed_mib(True,64,True)
    assert plan.fixed_mib(True,64,False)<plan.fixed_mib(True,1024,False)
    assert sorted(plan.ORDER)==list(range(20))
    assert set(plan.ORDER[:8])==set(range(6,14))
    for gpu,budget,chunk in [('RTX4060',5939,64),('RTX3070',6144,128)]:
        row=probe(gpu=gpu,chunk=chunk,budget_mib=budget)
        choice=plan.candidate(row)
        assert choice['resident']==8 and choice['chunk']==chunk and choice['required_mib']<=budget
        assert plan.candidate(probe(resident=8,peak_mib=4750),choice)['resident']>8
    for changes in (dict(peak_mib=5800),dict(offload=True),dict(chunk=1)):
        assert plan.candidate(probe(**changes)) is None
    full=probe(resident=20,head=True,serial=False,budget_mib=13445,peak_mib=10730,chunk=256)
    assert plan.candidate(full)['chunk']==1024


def test_reorder_only_placement_preserves_parameter_order(lab):
    plan=lab.placement_test
    blocks=[]
    for size in plan.PARAMS:
        param=SimpleNamespace(numel=lambda size=size:size,device=SimpleNamespace(type='cpu'))
        blocks.append(SimpleNamespace(parameters=lambda p=param:[p]))
    def place():
        for i,b in enumerate(blocks):
            b.parameters()[0].device.type='cuda' if i in model.gpu_layer_set else 'cpu'
    model=SimpleNamespace(blocks=blocks,_place_modules=place,_ckpt_eff_order=lambda:[2,1,0])
    identity=list(map(id,blocks))
    plan.place(model,plan.candidate(probe()))
    assert model._ckpt_order==(2,1,0)
    assert model.gpu_layer_set==set(range(6,14))
    assert model.gpu_layers==8 and model.serial_cohort_rows and not model.head_on_gpu
    assert list(map(id,blocks))==identity
    blocks.pop()
    with pytest.raises(ValueError):
        plan.place(model,plan.candidate(probe()))


@pytest.mark.parametrize('bad',[dict(pair='other'),dict(kernel='torch'),dict(compiled=True),
    dict(input_sha256='other'),dict(steps=16),dict(window_ce=[4.1,4.1,4.0]),
    dict(window_s=[1,float('nan'),1]),dict(attention='unsupported'),dict(status='oom')])
def test_unmatched_probe_never_selected(lab,bad):
    assert lab.tune.assess(probe(),probe(**bad))!='matched'


def test_protocol_separates_local_comparisons_from_uploads(lab):
    plan=lab.placement_test
    baseline=plan.candidate(probe())
    for n in (24,32,600):
        plan.validate(baseline,n,'fla-tuned')
    for n in (8,16,40):
        with pytest.raises(ValueError):
            plan.validate(baseline,n,'fla-tuned')
    for spec in (dict(mode='live'),dict(mode='native'),dict(mode='baseline'),
                 {**baseline,'resident':21},{**baseline,'chunk':0},{**baseline,'serial':1}):
        with pytest.raises(ValueError):
            plan.validate(spec,600,'fla-tuned')


def test_speedup_requires_margin_and_consistent_windows(lab):
    assert not lab.tune.faster(probe(),probe(tok_s=1110,window_s=[55]*3))
    assert not lab.tune.faster(probe(),probe(tok_s=1350,window_s=[30,62,62]))
    assert not lab.tune.faster(probe(),probe(tok_s=1350,window_s=[48]*3,peak_mib=5550))
    assert lab.tune.faster(probe(),probe(tok_s=1350,window_s=[48]*3))


def test_measure_again_and_keep_last_safe_choice(lab,tmp_path):
    runs=[]
    def launch(dest,n,case,tuning,extra):
        assert n==32
        runs.append((case,tuning,extra))
        return [probe(),probe(tok_s=1400,window_s=[47]*3,resident=8,peak_mib=4700),dict(status='oom')][len(runs)-1]
    result=lab.tune.compare(tmp_path,launch)
    assert result['plan']['resident']==8 and len(runs)==3
    assert runs[-1][1]['resident']>8
    assert result['extra']['SENECA_EXPECT_PAIR']=='never-store-this'
    assert len({r[2]['SENECA_PAIR_KEY'] for r in runs})==1
    text=(tmp_path/'comparison.json').read_text()
    assert 'never-store-this' not in text and runs[0][2]['SENECA_PAIR_KEY'] not in text
    assert json.loads(text)['runs']['placement-1']['change_pct']==27.27


def test_live_versions_remain_offline(lab,tmp_path):
    runs=[]
    def launch(dest,n,case,tuning,extra):
        lab.placement_test.validate(tuning,n,case)
        if tuning['mode']=='live':
            assert tuning['compiled'] is False
        runs.append(tuning['mode'])
        return probe()
    assert lab.tune.compare(tmp_path,launch,live=True) is None
    assert runs==['legacy','live','native']
    assert json.loads((tmp_path/'comparison.json').read_text())['live_client']==lab.protocol.RELEASE


def test_reference_retries_without_placement_and_excludes_private_data(lab,tmp_path,monkeypatch):
    module=lab.benchmark
    monkeypatch.setattr(module,'calibrate',lambda *a:dict(selected='fla-tuned'))
    monkeypatch.setattr(module,'send',lambda *a:None)
    monkeypatch.setattr(lab.tune,'compare',lambda *a:dict(plan={},extra={}))
    runs=[]
    def launch(dest,n,case,**kw):
        runs.append((n,bool(kw)))
        if kw:
            (tmp_path/'failure.json').write_text('{"status":"oom"}')
            return False
        dest.mkdir()
        (dest/'packet.gz').write_bytes(b'test')
        from transfer import MEASUREMENTS
        event=dict(dict.fromkeys(MEASUREMENTS,0),run=lab.protocol.RUN,client=lab.protocol.RELEASE,n=n,status='ok',gzip_sha256=hashlib.sha256(b'test').hexdigest(),
                   packet_bytes=4,execution=dict(chunk=128))
        (dest/'result.json').write_text(json.dumps(event))
    module.run(tmp_path,None,launch,mode='reference',tune_memory=True)
    assert runs==[(24,True),(24,False),(600,False)]
    assert not (tmp_path/'failure.json').exists()
    (tmp_path/'memory-4.7').mkdir()
    (tmp_path/'memory-4.7/comparison.json').write_text('{"diagnostics":"PRIVATE"}')
    with zipfile.ZipFile(lab.start.package(tmp_path)) as z:
        assert set(z.namelist())=={'24.json','24.gz','600.json','600.gz'}
        assert b'PRIVATE' not in b''.join(z.read(n) for n in z.namelist())


def test_unavailable_sensors_do_not_break_measurement(lab,monkeypatch):
    mod=lab.telemetry
    monkeypatch.setattr(mod,'nvidia',lambda p:None)
    monitor=mod.Monitor('CUDA',None)
    monitor.sample()
    assert monitor.report(None,None)=={'samples':0}
    monitor.read=lambda:dict(power_w=100,gpu_pct=75)
    monitor.sample()
    assert monitor.report(None,None)==dict(samples=1,power_w=100,gpu_pct=75)


@pytest.mark.parametrize("flag",["--tune","--live-compare"])
def test_local_command_requires_consent_before_setup(lab,monkeypatch,tmp_path,flag):
    app=lab.start
    monkeypatch.setattr(app,'check_kit',lambda:None)
    monkeypatch.setattr(app,'WORK',tmp_path)
    monkeypatch.setattr(app,'FOLDER',tmp_path/'results')
    monkeypatch.setattr(app,'choose',lambda *a:pytest.fail("No setup without consent"))
    monkeypatch.setattr(sys,'argv',['start.py',flag])
    monkeypatch.setattr('builtins.input',lambda msg:'n')
    app.main()
    assert not list(tmp_path.rglob('*.json'))


def test_sampler_does_not_depend_on_step_duration(lab,monkeypatch):
    mod=lab.telemetry
    sampled=mod.threading.Event()
    def read():
        sampled.set()
        return dict(clock_mhz=1770,temp_c=float('nan'),power_cap_pct=100)
    monkeypatch.setattr(mod,'nvidia',lambda p:read)
    monitor=mod.Monitor('CUDA',None)
    monitor.start()
    assert sampled.wait(3)
    report=monitor.report(None,None)
    assert report['clock_mhz']==1770 and report['power_cap_pct']==100
    assert not monitor.thread.is_alive() and 'temp_c' not in report


def test_unmatched_fixed_settings_reported_without_speed_claim(lab,tmp_path):
    def launch(dest,n,case,tuning,extra):
        return probe(chunk=512 if tuning['mode']=='live' else 64)
    lab.tune.compare(tmp_path,launch,live=True)
    report=json.loads((tmp_path/'comparison.json').read_text())
    assert report['decision'].startswith('1/2')
    assert 'change_pct' not in report['runs']['client-4.60-fixed']
    assert report['runs']['client-4.60-planner']['change_pct']==0


def test_only_confirmed_plan_is_reused_in_reference_runs(lab,tmp_path,monkeypatch):
    mod=lab.benchmark
    monkeypatch.setattr(mod,'calibrate',lambda *args:dict(selected='fla-tuned'))
    monkeypatch.setattr(mod,'send',lambda *args:None)
    calls=[]
    def launch(dest,n,case,tuning,extra):
        calls.append(n)
        if n==32:
            if tuning['mode']=='baseline':
                return probe()
            return probe(resident=tuning['resident'],tok_s=1400,window_s=[47]*3,peak_mib=4700)
        assert tuning['resident']==8
        assert tuning['required_mib']>=4700+lab.placement_test.GUARD
        assert extra['SENECA_EXPECT_PAIR']=='never-store-this'
        dest.mkdir()
    mod.run(tmp_path,None,launch,mode='reference',tune_memory=True)
    assert calls==[32,32,32,24,600]


@pytest.fixture
def async_lab(lab):
    from seneca import full_wire
    sys.modules['full_wire']=full_wire
    lab.client=importlib.import_module('full_client')
    return lab


@pytest.mark.parametrize('value', [0., 2**-13, -2**-12, .01025])
def test_constant_row_keeps_used_values_and_numeric_limit(async_lab,value):
    import numpy as np
    gpu=importlib.import_module('full_gpu')
    wire=importlib.import_module('full_wire')
    codes=np.full(256,2,dtype=np.uint8)
    cents=np.array([-4.5,-1.5,value,4.5],dtype=np.float32)
    def original(values):
        return codes.copy(),cents.copy()
    codec=SimpleNamespace(_quantise_2bit_stat=original)
    with gpu.constant_centroids(codec,8):
        assert codec._quantise_2bit_stat is original
    with gpu.constant_centroids(codec,40):
        ix,levels=codec._quantise_2bit_stat(np.full(256,value))
        assert ix.tobytes()==codes.tobytes()
        assert levels[ix].tobytes()==cents[codes].tobytes()
        assert not levels[[0,1,3]].any()
        if abs(value)>.01:
            with pytest.raises(ValueError,match='Unstable'):
                wire.bounded(levels,.01)
        else:
            wire.bounded(levels,.01)
    assert codec._quantise_2bit_stat is original


def test_nonconstant_and_nonfinite_rows_unchanged_on_failure(async_lab):
    import numpy as np
    gpu=importlib.import_module('full_gpu')
    raw=np.array([-4.5,-1.5,0,4.5],dtype=np.float32)
    def original(values):
        return np.full(len(values),2,dtype=np.uint8),raw.copy()
    codec=SimpleNamespace(_quantise_2bit_stat=original)
    with pytest.raises(RuntimeError,match='abort'):
        with gpu.constant_centroids(codec,40):
            _,cents=codec._quantise_2bit_stat(np.array([0.,.0001]))
            assert cents.tobytes()==raw.tobytes()
            for bad in [np.nan,np.inf]:
                raw[0]=bad
                _,cents=codec._quantise_2bit_stat(np.zeros(256))
                assert cents.tobytes()==raw.tobytes()
            raise RuntimeError('abort')
    assert codec._quantise_2bit_stat is original


@pytest.mark.parametrize('flag,target,peer',[
    ('--async-peer','auto',True), ('--async-peer-cpu','cpu',True),
    ('--async-peer-fp32','fp32',True), ('--async-fp32','fp32',False),
    ('--async-cpu','cpu',False)])
def test_standalone_async_device_flags(async_lab,monkeypatch,flag,target,peer):
    seen=[]
    monkeypatch.setattr(async_lab.start,'check_kit',lambda:None)
    monkeypatch.setattr(async_lab.start,'async_test',lambda receipt,**kw:seen.append((receipt,kw)))
    monkeypatch.setattr(sys,'argv',['start.py',flag])
    async_lab.start.main()
    assert seen==[(False,dict(target=target,peer=peer))]


@pytest.mark.parametrize('target,backend',[('cpu','CPU'),('mps','MPS')])
def test_async_portable_probes_do_not_use_cuda(async_lab,tmp_path,monkeypatch,capsys,target,backend):
    env=importlib.import_module('setup_env')
    probe=importlib.import_module('gpu_check')
    metal=SimpleNamespace(is_available=lambda:True)
    torch=SimpleNamespace(backends=SimpleNamespace(mps=metal),__version__='test')
    mem=SimpleNamespace(available=24*2**30,total=32*2**30)
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'psutil',SimpleNamespace(virtual_memory=lambda:mem))
    monkeypatch.setattr(importlib.util,'find_spec',lambda name:True)
    assert probe.async_device(target)==43
    log=capsys.readouterr().out.encode()
    def run(cmd,**kwargs):
        assert cmd[-2:]==['async',target]
        assert all(kwargs['env'][k]=='' for k in ('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'))
        return SimpleNamespace(returncode=43,stdout=log)
    monkeypatch.setattr(env.subprocess,'run',run)
    if target=='mps':
        monkeypatch.setattr(sys,'platform','darwin')
    exe=env.choose_async(tmp_path,'auto' if target=='mps' else target)
    assert env.selected_backend(exe)==backend
    assert env.async_profile(exe)=='torch-'+target
    mem.available=10*2**30
    with pytest.raises(SystemExit,match='20 GiB'):
        probe.async_device(target)
    metal.is_available=lambda:False
    with pytest.raises(SystemExit,match='MPS unavailable'):
        probe.async_device('mps')


@pytest.mark.parametrize('cuda,hip,backend',[
    ('13.0',None,'CUDA'),(None,'7.2','ROCM')])
def test_auto_fp32_only_for_gpu_without_native_bf16(async_lab,monkeypatch,capsys,cuda,hip,backend):
    probe=importlib.import_module('gpu_check')
    gpu=SimpleNamespace(is_available=lambda:True,is_bf16_supported=lambda including_emulation:False)
    torch=SimpleNamespace(cuda=gpu,version=SimpleNamespace(cuda=cuda,hip=hip),__version__='test')
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'psutil',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'bitsandbytes.optim',SimpleNamespace(AdamW8bit=object()))
    monkeypatch.setattr(importlib.util,'find_spec',lambda name:True)
    monkeypatch.setattr(probe,'device_key',lambda *args:('e'*64,12288))
    assert probe.async_device('auto')==43
    assert 'SENECA_BACKEND '+backend in capsys.readouterr().out
    gpu.is_bf16_supported=lambda including_emulation:not including_emulation
    monkeypatch.setattr(probe,'main',lambda mode,key:(mode,key))
    assert probe.async_device('auto')==('existing','')
    assert probe.async_device('fp32')==43
    gpu.is_available=lambda:False
    with pytest.raises(SystemExit,match='CUDA or ROCm unavailable'):
        probe.async_device('auto')


def test_quick_uses_fastest_successful_kernel_and_keeps_fp32_separate(async_lab,monkeypatch,tmp_path):
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda _:('a'*64,20000,True))
    cache=profile.ProfileCache(tmp_path,'exe')
    cache.configure(None)
    seen=[]
    def launch(dest,n,case):
        seen.append(case)
        assert n==16
        return dict(status='ok',kernel=case.split('-')[0],precision='bf16',steps=n,
                    ce=4.,tok_s=6000 if case=='torch-tuned' else 5000)
    for _ in range(2):
        assert cache.quick(tmp_path,launch,lambda:None)=='torch-tuned'
    assert seen==['fla-tuned','torch-tuned']
    for case in ('torch-fp32','torch-mps','torch-cpu'):
        other=profile.ProfileCache(tmp_path,'exe')
        other.configure(case)
        assert not other.read()
        assert other.quick(tmp_path,launch,lambda:None)==case
        assert not other.valid('fla-tuned')
        other.measure(case,7200)
        assert other.seconds(case)==7200
    assert len(seen)==2


def test_adaptive_compute_limits(async_lab):
    from session import block_limit
    assert block_limit('torch-tuned',40,None,0)==900
    assert block_limit('torch-cpu',40,None,0)==1800
    slow=dict(steps=8,speed=40)
    fast=dict(steps=8,speed=8000)
    assert block_limit('torch-tuned',40,fast,10)==900
    assert block_limit('torch-fp32',40,slow,1600)==10800
    assert block_limit('torch-tuned',40,slow,1600)==3600
    assert 1800<block_limit('torch-fp32',40,dict(steps=8,speed=175),400)<10800


def test_async_encode_failure_preserves_working_profile(async_lab,monkeypatch,tmp_path):
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda _:('a'*64,16000,True))
    cache=profile.ProfileCache(tmp_path,'python')
    cache.remember('fla-tuned')
    def request(path,*args,**kwargs):
        assert path=='turn/0' and kwargs['body']==b''
        return dict(epoch='0'*32,state='uploading',offset=0,history=[],block=0)
    monkeypatch.setattr(async_lab.client,'request',request)
    monkeypatch.setattr(async_lab.client,'history',lambda *a:None)
    def failed(path,n,case,relay):
        assert n==40 and case=='fla-tuned'
        return dict(status='failed',phase='encode')
    with pytest.raises(profile.EncodeFailed,match='run.log'):
        async_lab.client.participate(tmp_path,'x'*43,failed,lambda:None,lambda *a,**kw:None,cache=cache)
    assert cache.read()=='fla-tuned'
    assert not list(tmp_path.rglob('packet.bin'))


def test_extended_pilot_protects_controls_only_before_first_step(async_lab,monkeypatch):
    gpu=importlib.import_module('full_gpu')
    class AdamW8bit:
        def __init__(self, cutoff):
            self.args=SimpleNamespace(min_8bit_size=cutoff)

    opts=[AdamW8bit(4096),AdamW8bit(8192),object()]
    for steps in (8,16,24,32,600):
        gpu.protect_controls(opts,steps,6144)
        assert opts[0].args.min_8bit_size==4096
    gpu.protect_controls(opts,40,6144)
    assert [o.args.min_8bit_size for o in opts[:2]]==[6145,8192]
    with pytest.raises(ValueError):
        gpu.protect_controls([AdamW8bit(None)],40,6144)
    monkeypatch.setenv('SENECA_VERIFIER_FP32_MOMENTS','1')
    replay=AdamW8bit(4096)
    gpu.protect_controls([replay],8,6144)
    assert replay.args.min_8bit_size==4096
    gpu.protect_controls([replay],40,6144)
    assert replay.args.min_8bit_size>gpu.MODEL


def test_optimizer_choice_is_local_and_recovers_before_training(async_lab,tmp_path,monkeypatch):
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda exe:(exe*64,16384,True))
    cache=profile.ProfileCache(tmp_path,'a')
    cache.host_adam('fla-tuned',True)
    assert profile.ProfileCache(tmp_path,'a').use_host_adam('fla-tuned')
    assert not profile.ProfileCache(tmp_path,'b').use_host_adam('fla-tuned')
    assert not cache.use_host_adam('torch-tuned')
    separate=profile.ProfileCache(tmp_path,'a')
    separate.configure('torch-fp32')
    assert not separate.use_host_adam('torch-fp32')
    for case in ('torch-cpu','torch-mps'):
        standalone=profile.ProfileCache(tmp_path,'a')
        standalone.configure(case)
        standalone.host_adam(case,True)
        assert not standalone.use_host_adam(case)
    calls=[]
    def launch(dest,n,case,relay,*,host_adam=False):
        assert n==40 and case=='fla-tuned'
        calls.append(host_adam)
        return dict(status='retry_memory' if host_adam else 'ok')
    plan=async_lab.client.AsyncPlan(tmp_path,launch,lambda:None,cache=cache,optimize=False,direct=True)
    trial=async_lab.client.encode_block(launch,tmp_path,'fla-tuned',object(),lambda:None,plan)
    assert calls==['saved',False] and trial['status']=='ok'
    assert not cache.use_host_adam('fla-tuned')
    cache.host_adam('fla-tuned',True)
    cache.forget()
    assert not cache.use_host_adam('fla-tuned')


def test_failed_upload_does_not_save_optimizer_choice(async_lab,tmp_path,monkeypatch):
    client=async_lab.client
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda _:('a'*64,16384,True))
    cache=profile.ProfileCache(tmp_path,'python')
    monkeypatch.setattr(client,'BASE',3)
    monkeypatch.setattr(client,'history',lambda *a:None)
    monkeypatch.setattr(client,'request',lambda *a,**k:
        dict(epoch='0'*32,state='uploading',offset=0,history=[],block=0,profile=None,sha=None))
    def upload(*a):
        raise client.Nope('interrupted')
    monkeypatch.setattr(client,'_send_packet',upload)
    def launch(dest,n,case,relay,host_adam=False):
        if not host_adam:
            return dict(status='centroid_outlier')
        (dest/'packet.bin').write_bytes(b'packet')
        return probe(steps=40)
    with pytest.raises(client.Nope,match='interrupted'):
        client.participate(tmp_path,'x'*43,launch,lambda:None,lambda *a,**kw:None,cache=cache,direct=True)
    assert not cache.use_host_adam('fla-tuned')
    assert len(list(tmp_path.rglob('packet.bin')))==1


@pytest.mark.parametrize('mode',['pilot','pilot_direct','pilot_peer'])
def test_driver_failure_before_model_and_enrollment(async_lab,tmp_path,monkeypatch,mode):
    desktop=importlib.import_module('desktop')
    setup=importlib.import_module('setup_env')
    from contextlib import nullcontext
    events=[]
    def forbidden(*args,**kw):
        pytest.fail('must not fetch study inputs, register, install or launch')
    app=SimpleNamespace(FOLDER=tmp_path,WORK=tmp_path,locked=nullcontext,choose=setup.choose,
        prepare_windows=forbidden, checkpoint=forbidden, reserve=forbidden, invoke=forbidden,call=forbidden)
    monkeypatch.setattr(async_lab.client,'available',lambda **kw:{})
    monkeypatch.setattr(setup,'candidates',lambda work:[Path(sys.executable)])
    monkeypatch.setattr(setup,'offer_setup',forbidden)
    monkeypatch.setattr(setup,'probe',lambda *a,**kw:('driver','do-not-forward-my-path'))
    monkeypatch.setattr(desktop,'event',lambda name,**kw:events.append((name,kw)))
    monkeypatch.setattr(desktop,'watch_parent',lambda *a:None)
    monkeypatch.setenv('SENECA_DESKTOP','1')
    with pytest.raises(SystemExit) as exc:
        desktop.main(app,[mode,'existing','consent-v1'])
    assert exc.value.code==3
    assert events==[('setup',{}),('block_failed',dict(phase='kernel_fallback',case='triton_driver'))]
    assert json.loads((tmp_path/'last-failure.json').read_text())==dict(
        phase='kernel_fallback',case='triton_driver',mode=mode)


def test_full_precision_moments_are_limited_to_roomy_r9700_async(async_lab,monkeypatch):
    gpu=importlib.import_module('full_gpu')
    monkeypatch.delenv('SENECA_VERIFIER_FP32_MOMENTS',raising=False)
    class AdamW8bit:
        def __init__(self):
            self.args=SimpleNamespace(min_8bit_size=4096)
    def cutoff(**changes):
        opts=dict(steps=40,case='fla-tuned',gpu='R9700',backend='ROCM',budget=30.29)
        opt=AdamW8bit()
        gpu.protect_controls([opt],control_size=6144,**{**opts,**changes})
        return opt.args.min_8bit_size
    assert cutoff()==gpu.MODEL+1
    assert cutoff(budget=16)==cutoff(case='torch-tuned')==cutoff(case='fla-lean')==6145
    assert cutoff(gpu='RTX5090',backend='CUDA')==cutoff(gpu='RX9070XT')==6145
    assert all(cutoff(steps=n)==4096 for n in (8,16,24,32,600))


def test_only_long_pilot_allows_calibrated_placement(async_lab):
    plan=async_lab.placement_test
    spec=plan.candidate(probe())
    plan.validate(spec,40,'fla-tuned',pilot=True)
    for n,case in [(8,'fla-tuned'),(32,'fla-tuned'),(24,'fla-tuned'),(40,'auto-bf16'),(40,'torch-production')]:
        with pytest.raises(ValueError):
            plan.validate(spec,n,case,pilot=True)
    for mode in ('baseline','native','live'):
        with pytest.raises(ValueError):
            plan.validate(dict(mode=mode),40,'fla-tuned',pilot=True)


def test_async_compares_once_and_retries_same_block_without_residue(async_lab,tmp_path,monkeypatch):
    lab=async_lab
    case='fla-tuned'
    monkeypatch.setattr(lab.benchmark,'calibrate',lambda *a:dict(selected=case,trials={case:probe()}))
    calls=[]
    relay=object()
    def launch(dest,n,profile,pilot=None,**kw):
        assert profile==case
        calls.append(n)
        if n==32:
            assert pilot is None
            if kw['tuning']['mode']=='baseline':
                return probe()
            return probe(resident=kw['tuning']['resident'],tok_s=1400,window_s=[47]*3,peak_mib=4700)
        assert pilot is relay
        if 'tuning' in kw:
            assert kw['extra']['SENECA_EXPECT_PAIR']=='never-store-this'
            assert dest.parent==tmp_path
            (dest/'packet.bin').write_bytes(b'bad')
            return dict(status='oom')
        assert not (dest/'packet.bin').exists()
        assert kw==({'retry':True} if len(calls)==5 else {})
        (dest/'packet.bin').write_bytes(b'clean')
        return dict(status='ok')
    plan=lab.client.AsyncPlan(tmp_path/'session',launch,lambda:None)
    assert plan.choice
    for _ in range(2):
        assert plan.run(launch,tmp_path,case,relay,lambda:None)['status']=='ok'
        assert (tmp_path/'packet.bin').read_bytes()==b'clean'
        (tmp_path/'packet.bin').unlink()
    assert not plan.choice and calls==[32,32,32,40,40,40]


def test_async_resume_does_not_run_probes_or_restore_a_device_choice(async_lab,tmp_path):
    (tmp_path/('f'*32)).mkdir()
    (tmp_path/'placement-471').mkdir()
    (tmp_path/'placement-471/profile.json').write_text('{"selected":"torch-lean"}')
    plan=async_lab.client.AsyncPlan(tmp_path,lambda *a:pytest.fail('GPU run on resume'),lambda:None)
    assert plan.choice is None and plan.profile is None  # pre-4.8 profile has no device binding


@pytest.mark.parametrize('reason',['cancel','time_limit'])
def test_async_never_retries_cancellation_or_expired_budget(async_lab,tmp_path,reason):
    plan=async_lab.client.AsyncPlan.__new__(async_lab.client.AsyncPlan)
    plan.profile='fla-tuned'
    plan.choice=dict(plan={},extra={})
    def launch(dest,n,case,relay,*,tuning,extra):
        (dest/'packet.bin').write_bytes(b'not complete')
        return dict(status='time_limit')
    def check():
        if reason=='cancel':
            raise InterruptedError
    if reason=='cancel':
        with pytest.raises(InterruptedError):
            plan.run(launch,tmp_path,plan.profile,None,check)
    else:
        assert plan.run(launch,tmp_path,plan.profile,None,check)['status']=='time_limit'
    assert not (tmp_path/'packet.bin').exists()


def test_async_skips_unnecessary_comparison_on_tight_budget(async_lab,tmp_path,monkeypatch):
    report=dict(selected='torch-lean',trials={'torch-lean':probe(peak_mib=5900)})
    monkeypatch.setattr(async_lab.benchmark,'calibrate',lambda *a:report)
    plan=async_lab.client.AsyncPlan(tmp_path,lambda *a:pytest.fail('no headroom'),lambda:None)
    assert plan.choice is None


@pytest.mark.parametrize('reason',['cancel','centroid_outlier','retry_memory','failed'])
def test_host_retry_is_bounded_and_can_be_cancelled(async_lab,tmp_path,reason):
    profile=importlib.import_module('async_profile')
    attempts=[]
    assignment=object()
    def launch(dest,n,case,relay,*,host_adam=False):
        assert relay is assignment and n==40 and case=='fla-tuned'
        attempts.append(host_adam)
        return dict(status=reason if host_adam else 'centroid_outlier')
    def check():
        if reason=='cancel':
            raise InterruptedError()
    expected={'cancel':InterruptedError,'retry_memory':profile.ProfileFailed}.get(reason,profile.EncodeFailed)
    with pytest.raises(expected):
        async_lab.client.encode_block(launch,tmp_path,'fla-tuned',assignment,check,None)
    assert attempts==([False] if reason=='cancel' else [False,True])
    assert not (tmp_path/'packet.bin').exists()


@pytest.mark.parametrize('opt,estimate,forced',[('adamw8bit',4,False),('adamw32',2,False),('adamw32',1,True)])
def test_mps_follows_live_fp32_cohort_planner(lab,opt,estimate,forced):
    profiles=importlib.import_module('profiles')
    seen=[]
    def recommend(sl,force_mode):
        seen.append((sl,force_mode))
        return estimate
    c=SimpleNamespace(
        optim_capability=SimpleNamespace(_predict_optim=lambda backend:opt if backend=='MPS' else None),
        batch_sizing=SimpleNamespace(recommend_batch_size_v17=recommend),
        placement=SimpleNamespace(_cohort_predegrade=lambda bs,est:bs>est))
    plan=profiles.settings('torch-mps',24,32,'MPS','MPS')
    assert plan==dict(serial=False,compile=True,chunk=None,ckpt=None)
    assert profiles.mps_plan(c,plan)==(opt,forced)
    safe=profiles.settings('torch-mps',24,32,'MPS','MPS',legacy=True)
    assert safe==profiles.settings('torch-cpu',24,32,'CPU','CPU')
    assert safe==dict(serial=True,compile=False,chunk=128,ckpt=28)
    assert profiles.mps_plan(c,safe)==('adamw32',True)
    assert seen==[(4096,opt)]


def test_metal_adam_protects_all_spk3_control_groups(async_lab):
    gpu=importlib.import_module('full_gpu')
    metal=type('MpsAdamW8bit',(),{})()
    metal.param_groups=[dict(min_8bit_size=v) for v in (4096,6144,8192)]
    gpu.protect_controls([metal],8,6144,backend='MPS')
    assert metal.param_groups[0]['min_8bit_size']==4096
    gpu.protect_controls([object(),metal],40,6144,backend='MPS')
    assert [g['min_8bit_size'] for g in metal.param_groups]==[6145,6145,8192]
    metal.param_groups[0]['min_8bit_size']=-1
    with pytest.raises(ValueError,match='Metal'):
        gpu.protect_controls([metal],40,6144,backend='MPS')


@pytest.mark.parametrize('status,phase,repeat',[
    ('oom','model',True),('failed','optimizer',True),('failed','compile',True),
    ('centroid_outlier','encode',True),('grad_error','optimizer',True),
    ('time_limit','optimizer',False),('failed','encode',False),('runtime_exit','startup',False),
    ('low_budget','startup',False),('ok','encode',False)])
def test_mps_fallback_is_bounded_and_preserves_input(async_lab,tmp_path,status,phase,repeat):
    client=async_lab.client
    cache=SimpleNamespace(single='torch-mps',quick=lambda *a,**k:'torch-mps')
    plan=client.AsyncPlan(tmp_path,None,lambda:None,cache=cache)
    calls=[]
    pilot=object()
    def launch(dest,n,case,relay,retry=False):
        assert relay is pilot and case=='torch-mps' and n==40
        calls.append(retry)
        (dest/'run.log').write_text(str(retry))
        return dict(status=status,phase=phase)
    plan.run(launch,tmp_path,'torch-mps',pilot,lambda:None)
    assert calls==([False,True] if repeat else [False])
    assert not (tmp_path/'packet.bin').exists()
    if repeat:
        assert (tmp_path/'first-attempt.log').read_text()=='False'
        plan.run(launch,tmp_path,'torch-mps',pilot,lambda:None)
        assert calls==[False,True,True]


def test_mps_no_restart_after_cancel_or_existing_packet(async_lab,tmp_path):
    client=async_lab.client
    cache=SimpleNamespace(single='torch-mps',quick=lambda *a,**k:'torch-mps')
    plan=client.AsyncPlan(tmp_path,None,lambda:None,cache=cache)
    def launch(*args):
        return dict(status='oom')
    checks=iter([False,True])
    def check():
        if next(checks):
            raise InterruptedError()
    with pytest.raises(InterruptedError):
        plan.run(launch,tmp_path,'torch-mps',None,check)
    (tmp_path/'packet.bin').write_bytes(b'existing')
    with pytest.raises(client.Nope,match='Unexpected packet'):
        plan.run(launch,tmp_path,'torch-mps',None,lambda:None)
    assert (tmp_path/'packet.bin').read_bytes()==b'existing'
    assert not plan.mps_safe


@pytest.mark.parametrize('startup',['quick','cached','direct','optimize','pause','repeat','outlier','peer','mps'])
def test_desktop_pilot_runs_private_probes_then_only_uploads_the_three_full_packets(
        async_lab,tmp_path,monkeypatch,startup):
    from contextlib import nullcontext
    import threading
    desktop=importlib.import_module('desktop')
    client=async_lab.client
    monkeypatch.setattr(desktop.shutil,'disk_usage',lambda _:SimpleNamespace(free=16*2**30))
    monkeypatch.setattr(client,'BASE',1)
    ticket='k'*43
    other='j'*43
    stop=threading.Event()
    tickets=iter([ticket,other,None])
    uploads=[]
    events=[]
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda exe:('a'*64,16384,True))
    cache=profile.ProfileCache(tmp_path,'python')
    case_name='torch-mps' if startup=='mps' else 'fla-tuned'
    if startup=='mps':
        env=importlib.import_module('setup_env')
        monkeypatch.setattr(env,'choose_async',lambda *a,**k:'python')
        monkeypatch.setattr(env,'async_profile',lambda exe:case_name)
        cache.configure(case_name)
    cache.measure(case_name,70)
    if startup in ('cached','optimize','outlier'):
        cache.remember('fla-tuned')
    monkeypatch.setattr(importlib.import_module('setup_env'),'selected_backend',lambda exe:'CUDA')
    stages=[]
    def request(path,auth=None,*,body=None,headers=None,**kwargs):
        if path=='study':
            return dict(version=0,spec=client.SPEC,peers='blind-v1',fp32=['torch-mps'])
        assert auth in (ticket,other)
        index=len(uploads)-(3 if auth==other else 0)
        if path.startswith('peer/'):
            assert startup=='peer' and path==f'peer/{index}/heartbeat'
            return dict(active=True)
        if path=='receipt':
            return dict(checks=[dict(turn=i,state='queued') for i in range(3)])
        if body==b'':
            if startup=='pause' and path=='turn/0' and index==1:
                return dict(epoch='0'*32,state='queued')
            assert path=='turn/'+str(index)
            if startup=='peer':
                assert headers['X-Seneca-Backend']=='CUDA' and headers['X-Seneca-Memory']=='medium'
                assert headers['X-Seneca-Peer']=='blind-v1'
                return dict(epoch='0'*32,block=index,state='uploading',base=0,history=[],
                            offset=0,sha=None,profile='fla-tuned',role='reviewer')
            return dict(epoch='0'*32,block=len(uploads),state='uploading',base=0,history=[],
                        offset=0,sha=None,profile=None)
        assert path==f'turn/{index}/0'
        assert headers['X-Seneca-Profile']==case_name
        assert 'PAIR' not in str(headers) and 'never-store-this' not in str(headers)
        uploads.append(body)
        return dict(offset=len(body),state='queued')
    monkeypatch.setattr(client,'request',request)
    def invoke(exe,data,dest,scratch,n,*,check,case,relay,tuning=None,extra=None):
        stages.append(n)
        if n==16:
            return probe(steps=16,compile_s=0,warmup_s=0,seconds=16,
                         tok_s=1100 if case=='fla-tuned' else 900)
        if n==32:
            assert relay is None and tuning and extra['SENECA_PAIR_KEY']
            if tuning['mode']=='baseline':
                return probe()
            return probe(tok_s=1400,window_s=[47]*3,resident=tuning['resident'],peak_mib=4700)
        assert n==40
        if startup=='mps':
            assert case=='torch-mps' and tuning is None
            if len(stages)==1:
                assert extra is None
                return dict(status='oom')
            assert extra=={'SENECA_MPS_SAFE':'1'}
        elif startup=='outlier':
            if len(stages)==1:
                assert extra is None
                return dict(status='centroid_outlier',phase='encode')
            assert extra=={'SENECA_ASYNC_HOST_ADAM':'1'}
        elif startup=='optimize':
            assert tuning['resident']==8
            assert extra['SENECA_EXPECT_PAIR']=='never-store-this'
        else:
            assert tuning is None and extra is None
        assert relay.assignment['block']==len(uploads)
        if startup=='pause' and not uploads:
            stop.set()
            check()
        (dest/'packet.bin').write_bytes(b'update'+bytes([len(uploads)]))
        if startup=='mps':
            return probe(steps=40,backend='MPS',kernel='torch',precision='fp32')
        return probe(steps=40)
    def reserve(path,*,mode):
        assert mode=='async'
        if (path/'session.token').exists():
            return (path/'session.token').read_text(),{}
        current=next(tickets)
        if current is None:
            raise importlib.import_module('transfer').EnrollmentFull()
        (path/'session.token').write_text(current)
        return current,{}
    app=SimpleNamespace(FOLDER=tmp_path,WORK=tmp_path,locked=nullcontext,STEPS=async_lab.protocol.STEPS,
        choose=lambda *a,**k:'python',reserve=reserve,invoke=invoke,prepare_windows=lambda _:None,
        verify_windows=lambda _:None,verify=lambda _:None,checkpoint=lambda:tmp_path,
        call=lambda _:dict(assignment=desktop.PLAN,beta4=desktop.LAB))
    mode={'optimize':'pilot_optimize','direct':'pilot_direct','peer':'pilot_peer'}.get(startup,'pilot')
    def run():
        desktop.execute(app,mode,False,lambda:None,lambda name,**d:events.append((name,d)),
                        stop=stop,repeat=startup=='repeat',target='mps' if startup=='mps' else None)
    run()
    folder=tmp_path/('full-peer' if startup=='peer' else 'full-long')
    if startup=='peer':
        assert [d['phase'] for k,d in events if k=='peer_role']==['reviewer']*3
        assert not (tmp_path/'async-start.json').exists()
        assert not (tmp_path/'full-long').exists()
    if startup=='pause':
        assert events[-1][0]=='paused' and len(uploads)==1
        assert not (folder/'finished').exists()
        assert [k for k,_ in events].count('finishing')==1
        stop.clear()
        run()
    total=6 if startup=='repeat' else 3
    assert (folder/'finished').exists()
    assert (folder/'session.token').read_text()==(other if total==6 else ticket)
    assert ticket not in str(events) and other not in str(events)
    assert [d['phase'] for k,d in events if k=='verification'][-1]=='P'*total
    assert [d['eta'] for k,d in events if k=='session' and d.get('case')][0]==210
    # MPS skips calibration. The fallback is scoped to this activation.
    assert cache.read()==(None if startup=='mps' else case_name)
    assert uploads==[b'update'+bytes([i]) for i in range(total)]
    phases=[x['phase'] for k,x in events if k=='stage' and 'phase' in x]
    if startup=='mps':
        assert phases==['fallback']*3 and stages==[40]*4
    elif startup=='optimize':
        assert phases==['baseline','candidate','candidate','tuned','tuned','tuned']
        assert stages.count(16)==4
    elif startup=='outlier':
        assert phases==['host_adam','host_saved','host_saved'] and stages==[40]*4
        assert profile.ProfileCache(tmp_path,'python').use_host_adam('fla-tuned')
    else:
        assert not phases and stages==([16] if startup in ('quick','pause','repeat') else [])+[40]*total
    assert 'never-store-this' not in str(events)
    assert events[-1][0]==('enrollment_limit' if startup=='repeat' else 'done')


def test_async_resume_does_not_mix_peer_consent(async_lab,tmp_path):
    import os
    c=async_lab.client
    assert c.study_folder(tmp_path,False)==tmp_path/'full-study'
    normal=c.study_folder(tmp_path,True)
    peer=c.study_folder(tmp_path,True,peer=True)
    for folder in (normal,peer):
        folder.mkdir()
        (folder/'session.token').write_text(folder.name)
    app=SimpleNamespace(reserve=lambda p,mode:(p/'session.token').read_text())
    for current in (normal,peer,normal):
        for folder in (normal,peer):
            os.utime(folder/'session.token',(1000,1000))
        assert c.reserve(app,current)==current.name
        assert c.study_folder(tmp_path,False)==current


@pytest.mark.parametrize('answer,mode',[('','pilot'),('d','pilot_direct'),('O','pilot_optimize')])
def test_async_launcher_choice_only_after_consent(async_lab,monkeypatch,answer,mode,tmp_path):
    monkeypatch.setattr(async_lab.start,'WORK',tmp_path)
    desktop=importlib.import_module('desktop')
    monkeypatch.setattr(async_lab.client,'available',lambda:None)
    calls=[]
    monkeypatch.setattr(desktop,'execute',lambda app,selected,*args,**kw:calls.append(selected))
    answers=iter(['n','y',answer])
    monkeypatch.setattr('builtins.input',lambda _:next(answers))
    async_lab.start.async_test(False)
    assert not calls
    async_lab.start.async_test(False)
    async_lab.start.async_test(True)
    assert calls==[mode,'pilot_receipt']


def test_async_profile_binds_runtime_device_cap_and_acceleration(lab,tmp_path,monkeypatch):
    profile=importlib.import_module('async_profile')
    gpu=importlib.import_module('gpu_check')
    props=SimpleNamespace(uuid='private-first-card',name='RTX5080',total_memory=16*2**30)
    torch=SimpleNamespace(__version__='2.14',version=SimpleNamespace(cuda='13',hip=None),
        cuda=SimpleNamespace(get_device_properties=lambda _:props,get_device_capability=lambda _:(12,0)))
    def device():
        return (*gpu.device_key(torch,True,'Triton 3.8'),True)
    monkeypatch.setattr(profile,'selected_device',lambda _:device())
    monkeypatch.setenv('SENECA_DESKTOP','1')
    monkeypatch.setenv('SENECA_DESKTOP_CAP','14')
    def cache():
        return profile.ProfileCache(tmp_path,'chosen')
    saved=cache()
    saved.remember('fla-matched')
    saved.measure('fla-matched',100)
    saved.measure('fla-matched',80)
    assert cache().seconds('fla-matched')==90 and cache().seconds('fla-tuned') is None
    assert cache().read()=='fla-matched'
    assert json.loads(saved.file.read_text())==dict(key=saved.key,profile='fla-matched')
    assert 'private' not in saved.file.read_text()
    props.uuid='another-card'
    assert cache().seconds('fla-matched') is None
    assert cache().read() is None
    props.uuid='private-first-card'
    torch.__version__='2.15'
    assert cache().read() is None
    torch.__version__='2.14'
    monkeypatch.setenv('SENECA_DESKTOP_CAP','8')
    assert cache().read() is None and cache().small
    monkeypatch.setenv('SENECA_DESKTOP_CAP','14')
    for bad in ['bad json','[]',json.dumps(dict(key=saved.key,profile='torch-production')),
                json.dumps(dict(key=saved.key,profile='unknown')),json.dumps(dict(key='bad',profile='torch-lean'))]:
        saved.file.write_text(bad)
        assert cache().read() is None
    saved.forget()
    assert saved.seconds('fla-matched') is None
    assert not saved.file.exists()


def test_quick_torch_only_small_card_and_no_reuse_after_failure(async_lab,tmp_path,monkeypatch):
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda _:('a'*64,8000,False))
    cache=profile.ProfileCache(tmp_path,'python')
    cache.remember('fla-tuned')
    assert cache.read() is None
    def failed(path,n,case):
        assert (n,case)==(16,'torch-lean')
        return dict(status='oom')
    with pytest.raises(profile.ProfileFailed):
        cache.quick(tmp_path,failed,lambda:None)
    assert cache.read() is None
    def run(path,n,case):
        return probe(steps=n,kernel='torch')
    assert cache.quick(tmp_path,run,lambda:None)=='torch-lean'
    monkeypatch.setattr(async_lab.client,'request',lambda *a,**k:
        dict(epoch='0'*32,state='uploading',offset=0,history=[],block=0))
    monkeypatch.setattr(async_lab.client,'history',lambda *a:None)
    def bad_block(path,n,case,relay):
        assert n==40 and case=='torch-lean'
        return dict(status='oom')
    with pytest.raises(profile.ProfileFailed):
        async_lab.client.participate(tmp_path,'x'*43,bad_block,lambda:None,lambda *a,**kw:None,cache=cache)
    assert cache.read() is None


def test_direct_no_identity_and_pending_receipt_never_probe(async_lab,tmp_path,monkeypatch):
    profile=importlib.import_module('async_profile')
    monkeypatch.setattr(profile,'selected_device',lambda _:(None,0,False))
    cache=profile.ProfileCache(tmp_path,'python')
    cache.remember('torch-lean')
    assert not cache.file.exists()
    def forbidden(*args,**kwargs):
        pytest.fail('unexpected GPU job')
    assert cache.quick(tmp_path,forbidden,lambda:None,direct=True)=='torch-lean'
    client=async_lab.client
    ticket='k'*43
    (client.session_dir(tmp_path,ticket)/('f'*32)).mkdir(parents=True)
    monkeypatch.setattr(client,'request',lambda *a,**k:dict(epoch='f'*32,state='queued'))
    monkeypatch.setattr(client,'show_receipt',lambda *a:None)
    client.participate(tmp_path,ticket,forbidden,lambda:None,lambda *a,**k:None,cache=cache)
    assert (tmp_path/'finished').exists()


def test_async_repeats_only_by_fresh_consent(async_lab,tmp_path,monkeypatch):
    core=importlib.import_module('async_run')
    desktop=importlib.import_module('desktop')
    monkeypatch.setattr(async_lab.start,'WORK',tmp_path)
    monkeypatch.setattr(async_lab.client,'available',lambda:None)
    assert core.preference(tmp_path)=='pilot'
    core.remember(tmp_path,'pilot_direct')
    calls=[]
    monkeypatch.setattr(desktop,'execute',lambda app,mode,*a,**kw:calls.append((mode,kw['repeat'])))
    answers=iter(['repeat','','','y',''])
    monkeypatch.setattr('builtins.input',lambda _:next(answers))
    for _ in range(3):
        async_lab.start.async_test(False)
    assert calls==[('pilot_direct',True),('pilot_direct',False)]
    (tmp_path/'async-start.json').write_text('"repeat-v1"')
    assert core.preference(tmp_path)=='pilot'
    with pytest.raises(SystemExit):
        desktop.main(None,['speed','existing','repeat-v1'])


def test_finish_signal_does_not_replace_setup_or_cancel(async_lab,monkeypatch):
    import queue
    import threading
    desktop=importlib.import_module('desktop')
    cancel,stop=threading.Event(),threading.Event()
    replies=queue.Queue()
    def read():
        yield b'y'
        yield b's'
        assert stop.is_set() and not cancel.is_set()
        yield b''
    stream=read()
    monkeypatch.setattr(desktop,'os',SimpleNamespace(read=lambda *a:next(stream)))
    desktop.watch_parent(cancel,replies,stop)
    assert replies.get_nowait()==b'y' and replies.empty() and cancel.is_set()


@pytest.mark.parametrize('code',[410,429])
def test_closed_study_never_retries_or_mistakes_transfer_failure_for_quota(async_lab,monkeypatch,code):
    import urllib.error
    transfer=importlib.import_module('transfer')
    def deny(req,timeout):
        raise urllib.error.HTTPError(req.full_url,code,'closed',{},None)
    monkeypatch.setattr(transfer.urllib.request,'build_opener',lambda *a:SimpleNamespace(open=deny))
    with pytest.raises(transfer.EnrollmentFull):
        async_lab.client.request('turn/1','ticket',body=b'')
    with pytest.raises(transfer.Nope) as failed:
        async_lab.client.request('turn/1/0','ticket',body=b'update')
    assert not isinstance(failed.value,transfer.EnrollmentFull)
    if code==429:
        with pytest.raises(transfer.EnrollmentFull):
            transfer.call('join',data=b'')


def test_async_verification_preserves_newer_pending_blocks(async_lab,monkeypatch):
    from concurrent.futures import Future
    import threading
    core=importlib.import_module('async_run')
    events=[]
    futures=[]
    def submit(*a,**kw):
        futures.append(Future())
        return futures[-1]
    watch=core.Monitor(None,lambda kind,**data:events.append((kind,data)),
                       threading.Event(),SimpleNamespace(submit=submit))
    watch.begin('private-ticket')
    watch.submitted(1)
    watch.submitted(2)
    assert events[-1][1]['phase']=='PP' and len(futures)==1
    futures[0].set_result({'phase':'A'})
    watch.tick()
    assert events[-1][1]['phase']=='AP'
    futures[1].set_exception(OSError())
    watch.finish()
    assert events[-1][0]=='checks_unavailable' and watch.last=='AP'
    assert 'private-ticket' not in str(events)
    rows=[dict(turn=0,state='accepted',lag=0,metrics={n:dict(cosine=.97,ratio=1.1)
          for n in ('controls','sparse','spk3','engram','all')}),
          dict(turn=1,state='running'),dict(turn=2,state='failed')]
    monkeypatch.setattr(async_lab.client,'request',lambda *a:dict(checks=rows))
    assert async_lab.client.read_checks('key',count=2)['phase']=='AP'
    assert async_lab.client.read_checks('key',count=3)['phase']=='APF'
    rows[0]['turn']=1
    with pytest.raises(ValueError):
        async_lab.client.read_checks('key',count=2)
