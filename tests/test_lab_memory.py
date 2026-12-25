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
           'live_view','study','transfer','setup_env','start','full_client','desktop','full_wire')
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
    model=SimpleNamespace(blocks=blocks,_place_modules=place)
    identity=list(map(id,blocks))
    plan.place(model,plan.candidate(probe()))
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
    assert runs==['baseline','live','native']
    assert json.loads((tmp_path/'comparison.json').read_text())['live_client']==lab.protocol.LIVE_RELEASE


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
        event=dict(dict.fromkeys(MEASUREMENTS,0),run=lab.protocol.RUN,n=n,status='ok',gzip_sha256=hashlib.sha256(b'test').hexdigest(),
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
    assert 'change_pct' not in report['runs']['client-4.52-fixed']
    assert report['runs']['client-4.52-planner']['change_pct']==0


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
