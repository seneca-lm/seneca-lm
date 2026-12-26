"""Beta 4 tests use private, disposable CPU-only HTTP sessions."""
import importlib
import inspect
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from seneca.coordinator import lab_async as service
from seneca.coordinator.lab_intake import Inbox, routes, digest
from seneca.coordinator.lab_worker import cleanup

KIT=Path(__file__).resolve().parents[1]/'scripts/crowd_lab'


@pytest.fixture
def beta(monkeypatch):
    monkeypatch.syspath_prepend(str(KIT/'kit'))
    monkeypatch.syspath_prepend(str(KIT))
    modules=('benchmark','profiles','online','session','protocol','study','live_view','transfer')
    saved={k:sys.modules.pop(k) for k in modules if k in sys.modules}
    try:
        yield importlib.import_module('benchmark')
    finally:
        for k in modules:
            sys.modules.pop(k,None)
        sys.modules.update(saved)


def trial(gpu='RTX5080',status='ok',tok_s=4000,peak=10000):
    r=dict(gpu=gpu,platform='Windows',steps=16,status=status,capacity_mib=16000,budget_mib=13700,
           peak_mib=peak,serial=False,ckpt=28,chunk=128,resident=20,seconds=32,
           ce=4.,compiled=False,head=True,loss_ckpt=True,attention='sdpa',offload=False,compile_s=0.,warmup_s=16,tok_s=tok_s)
    return r


@pytest.fixture
def joined(tmp_path,beta):
    from profiles import LAB,PROBES
    inbox=Inbox(tmp_path/'inbox',public=True)
    options={'telemetry':{'tracing':False,'metrics':False,'logs':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**options)
    app.include_router(routes(inbox,'test'))
    with TestClient(app) as c:
        config=c.get('/v1/lab/study').json()
        assert LAB==config['beta4'] and config['assignment']['protocol']==2
        assert set(PROBES)==service.PROBES
        trials={k:beta.collect(trial()) for k in ('torch-matched','fla-matched','torch-production')}
        profile=dict(gpu='RTX5080',os='Windows',trials=trials,selected='fla-matched')
        tickets=[inbox.issue() for _ in range(2)]
        def post(i,op,n=0,data=b'',replay=False):
            headers={'Authorization':'Bearer '+tickets[i]}
            if replay:
                headers['X-Seneca-Replay']='controls-v1'
            if op=='receipt':
                return c.get('/v1/lab/receipt',headers=headers)
            return c.post(f'/v1/lab/b4/{op}/{n}',headers=headers,content=data)
        for i in range(2):
            assert post(i,'trials',data=json.dumps(profile).encode()).status_code==200
        yield post,inbox,tickets,profile


@pytest.fixture
def audit(monkeypatch,request):
    monkeypatch.setenv('SENECA_LAB_REPLAY','1')
    post,store,tickets,_=request.getfixturevalue('joined')
    data=np.full(service.COUNT,.0001,dtype='<f4').tobytes()
    before=post(0,'base')
    assert before.status_code==200
    r=post(0,'delta',data=data,replay=True)
    assert r.status_code==200 and r.headers['X-Applied']=='1'
    assert post(0,'delta',data=data,replay=True).content==r.content
    return post,store,data


def test_replay_requires_both_opt_ins(joined,monkeypatch):
    from seneca.coordinator import lab_replay
    post,store,_,_=joined
    data=np.full(service.COUNT,.0001,dtype='<f4').tobytes()
    assert post(0,'base').status_code==200
    assert post(0,'delta',data=data,replay=True).status_code==200
    assert lab_replay.claim(store) is None


def test_replay_after_failure_keeps_base_and_block_and_does_not_apply_twice(audit,tmp_path):
    from seneca.coordinator import lab_replay as queue, lab_replay_worker as worker
    post,store,data=audit
    assert post(1,'base').status_code==200
    assert post(1,'delta',data=data).status_code==200  # legacy client
    assert post(1,'receipt').json()['replays']==[]
    assert post(0,'receipt').json()['replays'][0]['state']=='waiting'
    assert not worker.once(store,[(0,tmp_path)],None,time.monotonic()+10)
    for key,value in dict(vendor='0x1002',mem_info_vram_total=32*2**30,
                          mem_info_vram_used=0,gpu_busy_percent=40).items():
        (tmp_path/key).write_text(str(value))
    devices=[(0,tmp_path),(1,tmp_path)]
    assert not worker.once(store,devices,None,time.monotonic()+10)
    (tmp_path/'gpu_busy_percent').write_text('0')
    used=[]
    def run(job,index,path,check):
        used.append(index)
        assert job['block']==0 and job['base']==bytes(service.SIZE) and job['case']=='fla-matched'
        if index==0:
            raise RuntimeError('lost GPU')
        check()
        return data
    for _ in range(2):
        assert worker.once(store,devices,run,time.monotonic()+10)
    assert used==[0,1] and queue.claim(store) is None
    assert post(0,'receipt').json()['replays']==[
        dict(turn=0,state='checked',cosine=pytest.approx(1.),ratio=pytest.approx(1.))]
    with store.db() as db:
        assert db.execute('SELECT max(version) FROM b4_models').fetchone()[0]==2
        assert db.execute('SELECT delta FROM b4_replays').fetchone()[0] is None


def test_crashed_replay_lease_and_late_result(audit):
    from seneca.coordinator import lab_replay as queue
    post,store,data=audit
    with ThreadPoolExecutor(2) as pool:
        claims=list(pool.map(queue.claim,[store,store]))
    assert claims.count(None)==1
    lost=next(c for c in claims if c)
    assert post(0,'receipt').json()['replays'][0]['state']=='running'
    with store.db() as db:
        db.execute('UPDATE b4_replays SET until=0')
    again=queue.claim(store)
    assert again['owner']!=lost['owner']
    assert not queue.renew(store,lost) and not queue.finish(store,lost,data)
    opposite=(-np.frombuffer(data,'<f4')).astype('<f4').tobytes()
    assert queue.finish(store,again,opposite)
    assert post(0,'receipt').json()['replays'][0]['cosine']==pytest.approx(-1)
    cleanup(store,int(time.time())+23*86400)
    with store.db() as db:
        assert db.execute('SELECT count(*) FROM b4_replays').fetchone()[0]==0


def test_replay_retry_budget_and_invalid_values(audit):
    from seneca.coordinator import lab_replay as queue
    post,store,data=audit
    for _ in range(queue.ATTEMPTS):
        job=queue.claim(store)
        with pytest.raises(ValueError):
            queue.finish(store,job,bytes(service.SIZE))
        assert queue.finish(store,job)
    assert queue.claim(store) is None
    assert post(0,'receipt').json()['replays'][0]['state']=='failed'


def test_online_lag_concurrent_and_idempotent(joined):
    post,inbox,tickets,_=joined
    payload=np.full(service.COUNT,.0001,dtype='<f4').tobytes()
    for i in range(2):
        r=post(i,'base')
        assert int(r.headers['X-Block'])==i
        assert post(i,'base').headers['X-Block']==str(i)
        assert r.headers['X-Base']=='0' and r.content==bytes(service.SIZE)
    with ThreadPoolExecutor(2) as pool:
        replies=list(pool.map(lambda i:post(i,'delta',data=payload),range(2)))
    assert sorted(int(r.headers['X-Applied']) for r in replies)==[1,2]
    for i,r in enumerate(replies):
        assert post(i,'delta',data=payload).content==r.content
        assert post(i,'delta',data=bytes(service.SIZE)).status_code==409
        assert post(i,'base',1).status_code==409
        scores=dict(before=4,after=3.9,immediate=3.99,base=4,undamped=3.89)
        assert post(i,'metrics',data=json.dumps(scores).encode()).status_code==200
        r=post(i,'base',1)
        assert r.headers['X-Base']=='2'
        np.testing.assert_allclose(np.frombuffer(r.content,'<f4'),.0001*(1+32/33),rtol=1e-6)
    with inbox.db() as db:
        events=[service.report(db,digest(t))['exchanges'][0] for t in tickets]
    assert sorted(r['lag'] for r in events)==[0,1]
    stale=next(r for r in events if r['lag'])
    assert stale['weight']==pytest.approx(32/33)
    assert stale['damping_effect']==pytest.approx(.01)
    cleanup(inbox,int(time.time())+23*86400)
    with inbox.db() as db:
        assert db.execute('SELECT version FROM b4_models').fetchall()[0][0]==2
        assert db.execute('SELECT count(*) FROM b4_models').fetchone()[0]==1
        assert service.report(db,digest(tickets[0])) is None


def test_base_without_content_length(joined):
    post,inbox,tickets,_=joined
    # An iterator sends the request without Content-Length, as seen behind the proxy.
    bad=post(0,'base',data=iter([b'x']))
    assert 'content-length' not in bad.request.headers
    assert bad.status_code==413
    assert post(0,'base',data=b'x').status_code==413
    with inbox.db() as db:
        assert db.execute('SELECT count(*) FROM b4_rounds').fetchone()[0]==0
    first=post(0,'base',data=iter([b'']))
    assert 'content-length' not in first.request.headers
    assert first.status_code==200 and first.content==bytes(service.SIZE)
    repeat=post(0,'base')
    assert repeat.headers['X-Block']==first.headers['X-Block']=='0'
    assert repeat.headers['X-Base']==first.headers['X-Base']=='0'
    for op in ('delta','metrics','trials'):
        assert post(0,op,data=iter([b'{}'])).status_code==413


def test_exchange_rejects_bad_payloads(joined):
    post,inbox,tickets,profile=joined
    assert post(0,'metrics',data=b'{}').status_code==409
    assert post(0,'base',3).status_code==422
    assert post(0,'delta',data=bytes(service.SIZE)).status_code==409
    assert post(0,'base').status_code==200
    for v in (float('nan'),float('inf'),0.,1.,.001):
        assert post(0,'delta',data=np.full(service.COUNT,v,dtype='<f4').tobytes()).status_code==422
    assert post(0,'delta',data=bytes(service.SIZE+1)).status_code==413
    assert post(0,'delta',data=b'bad').status_code==422
    profile['trials']['torch-matched']['private_log']='hidden'
    assert post(0,'trials',data=json.dumps(profile).encode()).status_code==422
    with inbox.db() as db:
        db.execute('UPDATE jobs SET expires=0 WHERE id=?',(digest(tickets[0]),))
    assert post(0,'base').status_code==403


def test_tuning_excludes_fp32_and_high_pressure(tmp_path,beta):
    def run(folder,n,case):
        assert n==16
        assert case!='torch-production'
        speed={'torch-production':16000,'fla-matched':7000,'fla-tuned':8500}.get(case,2000)
        return trial(tok_s=speed,peak=13699 if case=='fla-tuned' else 9000)
    report=beta.calibrate(tmp_path,run)
    assert report['selected']=='fla-matched'
    assert report['trials']['torch-production']['status']=='unavailable'
    assert report['trials']['torch-production']['steps']==0
    assert not (tmp_path/'torch-production').exists()
    assert 'fla-lean' in report['trials']
    service.validate_trials(report)
    assert beta.calibrate(tmp_path,None)==report


def test_fp32_only_after_all_bf16_options_failed(tmp_path,beta):
    calls=[]
    def run(folder,n,case):
        calls.append(case)
        return trial(status='ok' if case=='torch-production' else 'oom')
    report=beta.calibrate(tmp_path,run)
    assert calls[-1]=='torch-production' and calls.count('torch-production')==1
    assert report['selected'] is None
    service.validate_trials(report)
    assert beta.calibrate(tmp_path,None)==report


def test_preserve_old_fp32_receipt_without_running_it_again(tmp_path,beta):
    old=tmp_path/'torch-production'
    old.mkdir()
    (old/'trial.json').write_text(json.dumps(trial(tok_s=1234)))
    def run(folder,n,case):
        assert case!='torch-production'
        return trial()
    report=beta.calibrate(tmp_path,run)
    assert report['trials']['torch-production']['tok_s']==1234
    service.validate_trials(report)


def test_retry_missing_fla_only_before_profile_is_saved(tmp_path,beta):
    dest=tmp_path/'fla-matched'
    dest.mkdir()
    (dest/'trial.json').write_text(json.dumps(trial(status='unavailable')))
    calls=[]
    def run(folder,n,case):
        calls.append(case)
        return trial(status='unavailable' if case=='fla-matched' else 'ok')
    report=beta.calibrate(tmp_path,run)
    assert calls.count('fla-matched')==1
    assert report['trials']['fla-matched']['status']=='unavailable'
    assert beta.calibrate(tmp_path,None)==report


def test_unavailable_fla_and_oom_recovery(tmp_path,beta,monkeypatch):
    from profiles import settings
    assert settings('torch-tuned',3.5,6,'RTX3060','CUDA',legacy=True)['serial']
    for kind in ('torch','fla'):
        assert settings(kind+'-tuned',13.5,16,'RTX5080','CUDA')==dict(
            serial=False,compile=True,ckpt=None,chunk=None)
    assert settings('torch-lean',3.5,6,'RTX3060','CUDA')['chunk']==32
    assert settings('torch-production',3.5,6,'RTX3060','CUDA')['ckpt'] is None
    def run(folder,n,case):
        if case.startswith('fla'):
            return trial(status='unavailable')
        if case=='torch-matched':
            return trial(status='oom')
        return trial()
    report=beta.calibrate(tmp_path,run)
    assert report['selected']=='torch-lean'
    assert 'fla-tuned' not in report['trials']
    service.validate_trials(report)


def test_reference_retry_does_not_repeat_async(tmp_path,beta,monkeypatch):
    from profiles import TRIAL
    def send(ticket,op,turn,body):
        assert op=='trials'
        service.validate_trials(json.loads(body))
    monkeypatch.setattr(beta,'send',send)
    calls=[]
    def launch(dest,n,case,relay=None):
        calls.append((n,case))
        dest.mkdir(exist_ok=True)
        if n==TRIAL:
            return trial(tok_s=8000 if case=='fla-tuned' else 2000)
        if relay:
            assert n==8 and case=='fla-tuned'
            relay.done=True
            return trial()
        if n==24 and case=='fla-tuned':
            (tmp_path/'failure.json').write_text('{"status":"oom"}')
            return False
    beta.run(tmp_path,'test',launch)
    assert calls[-3:]==[(24,'fla-tuned'),(24,'fla-lean'),(600,'fla-lean')]
    assert sum(1 for n,_ in calls if n==8)==3
    assert not (tmp_path/'failure.json').exists()
    assert (tmp_path/'oom-24.json').exists()
