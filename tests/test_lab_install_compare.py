"""Offline before/after flow, opt-in and private intake. No real GPU or downloads."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import sqlite3

import inspect
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from seneca.coordinator.lab_intake import Inbox, routes, STUDY
from seneca.coordinator.lab_install_compare import INPUT

BASE = Path(__file__).resolve().parents[1]/'scripts/crowd_lab'
HEADERS = {'x-seneca-study':STUDY,'x-seneca-consent':'private-compare-v1','content-type':'application/json'}


@pytest.fixture
def lab(tmp_path,monkeypatch):
    modules = ('compare','start','setup_env','session','study','live_view','profiles','protocol',
               'transfer','online','benchmark','gpu_check')
    monkeypatch.syspath_prepend(str(BASE))
    monkeypatch.syspath_prepend(str(BASE/'kit'))
    saved = {k:sys.modules.pop(k) for k in modules if k in sys.modules}
    try:
        comp = importlib.import_module('compare')
        app = importlib.import_module('start')
        app.WORK = tmp_path
        app.FOLDER = tmp_path/'beta4'
        app.check_kit = lambda: None
        app.verify_windows = lambda path: None
        app.prepare_windows = lambda py:(tmp_path/'windows.bin').write_bytes(b'test')
        app.checkpoint = lambda: tmp_path
        app.verify = lambda path: None
        app.call = app.upload = app.reserve = lambda *a,**kw: pytest.fail('unexpected network')
        monkeypatch.setattr(comp.shutil,'disk_usage',lambda _: SimpleNamespace(free=64*2**30))
        monkeypatch.setattr(comp,'available',lambda work: ('old',None))
        monkeypatch.setattr(comp,'hashlib',SimpleNamespace(sha256=lambda *a:SimpleNamespace(hexdigest=lambda:INPUT)))
        yield comp,app
    finally:
        for k in modules:
            sys.modules.pop(k,None)
        sys.modules.update(saved)


def simulate(lab,monkeypatch,answers=('y','y',''),bad=None):
    comp,app=lab
    steps=[]
    s=comp.setup_env
    monkeypatch.setattr(s,'profile',lambda:'rocm7.2/linux/cp312')
    monkeypatch.setattr(s,'probe',lambda py,key='',**kw:('ready' if key else 'torch','probe'))
    def install(target,key,baseline=False,extras_only=False):
        if steps==['bootstrap','before']:
            assert extras_only
        steps.append('bootstrap' if baseline else 'install')
        return 'accelerated'
    monkeypatch.setattr(s,'install',install)
    monkeypatch.setattr(s,'install_packages',install)
    def invoke(py,model,dest,scratch,n,case,extra):
        assert n==32 and extra['SENECA_PAIR_KEY'] and model==app.WORK
        steps.append(dest.name)
        kernel=case.split('-')[0]
        times={'before':[32.,32.,32.],'control':[16.,16.,16.],'after':[7.,8.,9.]}[dest.name]
        old=dest.name=='before' and 'install' not in steps and py!='ready'
        row=dict(status='ok',gpu='R9700',backend='ROCM',platform='Linux',precision='bf16',
                 kernel=kernel,steps=32,pair='discard-me',input_sha256=INPUT,window_s=times,
                 tok_s=196608/sum(times),peak_mib=10500,capacity_mib=32000,budget_mib=29000,
                 torch='2.14.1+rocm7.2',bits='0.50.2',triton='3.8.0',fla='absent' if old else '0.6.2',
                 attention='sdpa',ce=4.2,compiled=False,offload=False,serial=False,
                 head=True,ckpt=16,loss_ckpt=True,chunk=512,resident=20,compile_s=0.1,warmup_s=8.)
        if dest.name=='after' and bad:
            row.update(bad)
        return row
    app.invoke=invoke
    answers=iter(answers)
    monkeypatch.setattr('builtins.input',lambda msg:next(answers))
    monkeypatch.setattr(sys,'argv',['start.py','--compare'])
    app.main()
    path = app.WORK/'compare-4.5'/'latest.json'
    if path.exists():
        assert 'discard-me' not in path.read_text()
    return steps,json.loads(path.read_text()) if path.exists() else None


@pytest.mark.parametrize('before,after,sequence,mode',[
    ('old',None,['before','install','control','after'],'isolated-install'),
    (None,None,['bootstrap','before','install','control','after'],'fresh-install'),
    ('old','ready',['before','control','after'],'existing-runtime'),
    ('ready','ready',['before','after'],'kernel-only'),
])
def test_order(lab,monkeypatch,before,after,sequence,mode):
    comp,app=lab
    monkeypatch.setattr(comp,'available',lambda _: (before,after))
    app.FOLDER.mkdir()
    (app.FOLDER/'received.txt').write_text('prior')
    steps,report=simulate(lab,monkeypatch)
    assert steps==sequence and report['mode']==mode and report['measured_tokens']==196608
    assert (app.FOLDER/'received.txt').read_text()=='prior'
    assert report['comparisons']['FLA vs Torch in same runtime']['ratio']==(4 if before==after and before else 2)
    if mode!='kernel-only':
        assert report['comparisons']['Full setup vs baseline']['percent']==300
    else:
        assert 'Full setup' not in comp.results(app.WORK)


@pytest.mark.parametrize('bad',[dict(pair='other'),dict(kernel='torch'),dict(steps=16),
    dict(input_sha256='wrong'),dict(status='oom'),dict(tok_s=0),dict(ce=float('nan')),
    dict(window_s=[1.,2.]),dict(status='kernel_fallback')])
def test_mismatch_blocks_ratio_and_return(lab,monkeypatch,bad):
    comp,app=lab
    with pytest.raises(RuntimeError,match='No speedup'):
        simulate(lab,monkeypatch,bad=bad)
    assert 'Incomplete' in comp.results(app.WORK)
    assert 'speedup calculated' in comp.results(app.WORK)


def test_decline_before_setup_and_report(lab,monkeypatch):
    assert simulate(lab,monkeypatch,[''])==([],None)
    assert simulate(lab,monkeypatch,['y',''])[0]==['before']


def test_report_labels_plan_change(lab,monkeypatch):
    comp,_=lab
    _,report=simulate(lab,monkeypatch,bad=dict(chunk=256))
    assert 'plan changed' in comp.summary(report)


def approved(lab,monkeypatch):
    _,app=lab
    calls=[]
    def send(action,data,extra):
        assert action=='compare' and extra['X-Seneca-Consent']=='private-compare-v1'
        calls.append(json.loads(data))
        return dict(comparison='private-compare-v1')
    app.call=send
    simulate(lab,monkeypatch,['yes','yes','SEND'])
    assert len(calls)==1 and 'pair' not in calls[0]['runs']['before']
    return calls[0]


def client(home,public=True):
    opts={'telemetry':{'logs':False,'metrics':False,'tracing':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**opts)
    app.include_router(routes(Inbox(home,public=public),'test-salt'))
    return TestClient(app)


URL='/v1/lab/compare'


def test_compare_version_allowlist(lab,monkeypatch,tmp_path):
    from seneca.coordinator.lab_intake import ASSIGNMENT,TRAINER_455,TRAINER_460
    payload=approved(lab,monkeypatch)
    assert payload['client']==TRAINER_460
    http=client(tmp_path)
    for trainer in (TRAINER_460,TRAINER_455,ASSIGNMENT['client']):
        assert http.post(URL,json=dict(payload,client=trainer),headers=HEADERS).status_code==200
    assert http.post(URL,json=dict(payload,client='0'*40),headers=HEADERS).status_code==400


def test_private_idempotent_intake(lab,monkeypatch,tmp_path):
    payload=approved(lab,monkeypatch)
    http=client(tmp_path)
    for _ in range(2):
        response=http.post(URL,json=payload,headers=HEADERS)
        assert response.json()==dict(study=STUDY,comparison='private-compare-v1')
    assert http.get(URL).status_code==405
    with sqlite3.connect(tmp_path/'jobs.sqlite3') as db:
        assert db.execute('select count(*) from jobs').fetchone()==(0,)
    with sqlite3.connect(tmp_path/'comparisons.sqlite3') as db:
        assert db.execute('select count(*) from comparisons').fetchone()==(1,)
    assert http.post(URL,json=payload).status_code==403
    assert client(tmp_path,False).post(URL,json=payload,headers=HEADERS).status_code==403
    assert http.post(URL,content=b'x'*8200,headers=HEADERS).status_code==413


@pytest.mark.parametrize('change',[dict(log='no'),dict(gpu='RTX5080'),dict(torch='2.8'),
    dict(kernel='torch'),dict(tok_s=1.),dict(window_s=[-1.,2.,3.]),dict(ckpt=200),dict(compiled=1)])
def test_bad_submission(lab,monkeypatch,tmp_path,change):
    obj=approved(lab,monkeypatch)
    obj['runs']['after'].update(change)
    assert client(tmp_path).post(URL,json=obj,headers=HEADERS).status_code==400
    assert not (tmp_path/'comparisons.sqlite3').exists()


def test_group_control_and_install_separately(lab,monkeypatch):
    from compare_summary import summarize
    data=approved(lab,monkeypatch)
    control=json.loads(json.dumps(data))
    control['mode']='kernel-only'
    control['runs']['before']=control['runs'].pop('control')
    groups=summarize([data,control])
    assert sorted((k[2],k[-1],n,r) for k,n,r in groups)==[
        ('isolated-install','FLA vs Torch',1,2.0),
        ('isolated-install','Torch vs Torch',1,2.0),
        ('isolated-install','whole setup',1,4.0),
        ('kernel-only','FLA vs Torch',1,2.0)]


def test_repeat_send_requires_new_consent(lab,monkeypatch):
    _,app=lab
    simulate(lab,monkeypatch)
    monkeypatch.setattr(sys,'argv',['start.py','--send-comparison'])
    monkeypatch.setattr('builtins.input',lambda msg:'Y')
    app.main()


def test_study_repeat_keeps_receipts_and_resumes(lab,monkeypatch):
    _,app=lab
    first=app.FOLDER
    first.mkdir()
    assert app.study_folder(True)==first
    (first/'received.txt').write_text('first')
    (first/'session.token').write_text('old')
    monkeypatch.setattr(sys,'argv',['start.py','--repeat'])
    choices=iter(['y','','y','PUBLIC','y',''])
    monkeypatch.setattr('builtins.input',lambda prompt:next(choices))
    runs=[]
    def submit(folder, publish=False):
        assert not (folder/'session.token').exists()
        runs.append((folder,publish))
        if len(runs)==2:
            (folder/'received.txt').write_text('second')
    app.submit=submit
    for i in range(3):
        app.main()
    assert runs==[(first/'repeat-0001',False),(first/'repeat-0001',True),(first/'repeat-0002',False)]
    assert (first/'session.token').read_text()=='old' and (first/'received.txt').read_text()=='first'


@pytest.mark.parametrize('key,windows',[('rocm7.2/linux/cp312',False),
    ('cu130/linux/cp312',False),('cu130/windows/cp312',True)])
def test_install_stages_use_same_torch(lab,monkeypatch,tmp_path,key,windows):
    comp,app=lab
    setup=comp.setup_env
    import io
    import hashlib
    monkeypatch.setattr(setup,'PIP_HASH',hashlib.sha256(b'wheel').hexdigest())
    monkeypatch.setattr(setup.urllib.request,'urlopen',lambda *a,**kw:io.BytesIO(b'wheel'))
    calls=[]
    monkeypatch.setattr(setup.subprocess,'run',lambda cmd,**kw:calls.append(cmd))
    setup.install_packages(tmp_path,key,baseline=True)
    setup.install_packages(tmp_path,key,extras_only=True)
    before,_,after,_=calls
    assert 'fla-core==0.6.2' not in before and 'triton-windows==3.9.0.post30' not in before
    assert 'fla-core==0.6.2' in after and ('triton-windows==3.9.0.post30' in after)==windows
    assert any('torch-2.14.1' in x for x in before)
    assert not any('torch-2.14.1' in x for x in after)
    assert any('triton' in x for x in before)==(not windows)
