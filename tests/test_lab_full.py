"""Disposable SQLite and HTTP clients. No external network or GPU."""
import hashlib
import inspect
import io
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from seneca import full_wire as wire
from seneca.coordinator import lab_full as api
from seneca.coordinator.lab_intake import Inbox, TRAINER_460, digest
from seneca.coordinator.lab_compare import compare

ROOT = '/v1/lab/full'


@pytest.fixture
def numeric(monkeypatch):
    # Retain the real binary schema with just one SPK2 block and one Q4 row.
    layout = b''.join(struct.pack('<II', 4+i, 1) for i in range(124))
    monkeypatch.setattr(wire,'LAYOUT',hashlib.sha256(layout).hexdigest())
    monkeypatch.setattr(wire,'ROWS',1)
    monkeypatch.setattr(wire,'CONTROLS',124)
    size = 8+992+124*4+24+584
    for module in (wire,api):
        monkeypatch.setattr(module,'BASE',size)
        monkeypatch.setattr(module,'LIMIT',size+268*2)
    header = struct.pack('<4sf',b'SPK3',1.)+layout+np.full(124,.00001,dtype='<f4').tobytes()
    header += struct.pack('<4s5I',b'SPK2',4096,1,4096,256,256)
    idx = np.arange(256,dtype='<u2').tobytes()
    def make(seed=1):
        block = idx+bytes(64)+struct.pack('<4e',seed*.0001,0.,0.,0.)
        tail = struct.pack('<I4e',100,.00001,.00001,.00001,.00001)+bytes([0x99])*256
        return header+block+tail
    return make


@pytest.mark.parametrize("value", [.01206, -.01206, float("inf"), float("nan")])
def test_centroid_error_retries_only_finite_outliers(numeric,value):
    data=bytearray(numeric())
    struct.pack_into('<e',data,wire.BASE-8,value)
    with pytest.raises(ValueError,match='Unstable numeric values') as error:
        wire.decode(io.BytesIO(data))
    assert isinstance(error.value,wire.CentroidOutlier)==bool(np.isfinite(value))


def test_numeric_layout_and_replay(numeric):
    data = numeric()
    additions = []
    wire.decode(io.BytesIO(data),lambda *args:additions.append(args))
    assert len(additions)==126
    assert list(additions[-2][1][:5])==[0,1,2,3,128]
    assert additions[-1][0] and additions[-1][1][0]==100
    assert additions[-1][2].shape==(1,512)
    for bad in (data[:-1], data+b'!', b'X'+data[1:],data[:-1]+b'\x00',
                data[:1000]+struct.pack('<f',float('nan'))+data[1004:]):
        with pytest.raises(ValueError):
            wire.decode(io.BytesIO(bad))


@pytest.fixture
def pilot(tmp_path):
    inbox = Inbox(tmp_path)
    opts={'telemetry':{'logs':False,'metrics':False,'tracing':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app = FastAPI(**opts)
    app.include_router(api.routes(inbox))
    with TestClient(app) as c:
        yield inbox,c


def test_public_async_first_part_keeps_its_slot_and_mode(tmp_path,numeric,monkeypatch):
    inbox=Inbox(tmp_path,public=True)
    ticket=inbox.issue('network',days=7,kind='async')
    opts={'telemetry':{'logs':False,'metrics':False,'tracing':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**opts)
    app.include_router(api.routes(inbox,long=True))
    monkeypatch.setitem(wire.LONG,'part',2048)
    root=ROOT+'-long/turn/0'
    auth={'Authorization':'Bearer '+ticket}
    with TestClient(app) as c:
        first=c.post(root,headers=auth).json()
        data=numeric()
        h={**auth,'X-Pilot-Epoch':first['epoch'],'X-Packet-Size':str(len(data)),
           'X-Packet-SHA256':hashlib.sha256(data).hexdigest(),'X-Seneca-Profile':'fla-matched'}
        assert c.put(root+'/0',headers=h,content=data[:2048]).json()['offset']==2048
        # A retry of the assignment must never reset the empty-ticket timeout.
        assert c.post(root,headers=auth).json()['offset']==2048
        later=time.time()+5*3600
        monkeypatch.setattr(time,'time',lambda:later)
        inbox.issue('other',kind='async')
        assert c.post(root,headers=auth).json()['offset']==2048
        assert c.put(root+'/2048',headers=h,content=data[2048:]).json()['state']=='queued'


def test_http_resume_lag_retry_and_privacy(pilot,numeric,monkeypatch):
    inbox,c = pilot
    journal=api.Journal(inbox)
    monkeypatch.setitem(wire.SPEC,'part',2048)
    a,b = [{'authorization':'Bearer '+inbox.issue()} for _ in range(2)]
    def turn(h,n):
        return c.post(f'{ROOT}/turn/{n}',headers=h)
    assert turn({},0).status_code==403
    assert turn(a,1).status_code==409
    assert turn(a,0).json()['base']==turn(b,0).json()['base']==0
    assert turn(a,0).json()['block']!=turn(b,0).json()['block']
    epoch = turn(a,0).json()['epoch']
    assert c.put(f'{ROOT}/turn/0/0',headers=a,content=b'x').status_code==409
    assert c.get(f'{ROOT}/packet/{10**30}/0',headers=a).status_code==400
    def put(h,data,offset):
        return c.put(f'{ROOT}/turn/0/{offset}',headers={**h,'X-Pilot-Epoch':epoch,'X-Packet-Size':str(len(data)),
            'X-Packet-SHA256':hashlib.sha256(data).hexdigest(),'X-Seneca-Profile':'fla-matched'},content=data[offset:offset+2048])
    for version,h in enumerate((a,b),1):
        data = numeric(version)
        assert put(h,data,0).json()['offset']==2048
        assert turn(h,0).json()['offset']==2048
        assert put(h,data,0).status_code==409
        assert put(h,numeric(version+1),2048).status_code==409
        result = put(h,data,2048).json()
        assert result['accepted'] is None and result['state']=='queued'
        assert put(h,data,2048).json()==result
        assert journal.available()['version']==version-1
        job=api.claim(journal)
        assert job['base']==0 and job['block']==version-1
        assert api.finish(journal,job,data)
        assert put(h,data,2048).json()['accepted']==version
        receipt=c.get(ROOT+'/receipt',headers=h).json()['checks']
        assert len(receipt)==1 and receipt[0]['lag']==version-1
        assert receipt[0]['state']=='accepted'
    assert c.get(ROOT+'/packet/2/0',headers=a).status_code==403
    history = turn(a,1).json()['history']
    assert [r['lag'] for r in history]==[0,1]
    assert c.get(ROOT+'/packet/2/0',headers=a).content==numeric(2)[:2048]
    # The reference queue is untouched.
    assert inbox.status(digest(a['authorization'][7:]))['state']=='waiting'


def test_concurrent_arrivals_and_closure(pilot,numeric,monkeypatch):
    inbox,c = pilot
    journal=api.Journal(inbox)
    monkeypatch.setitem(wire.SPEC,'versions',2)
    keys=[digest(inbox.issue()) for _ in range(2)]
    for key in keys:
        journal.assign(key,0)
    def arrive(pair):
        key,n=pair
        data=numeric(n)
        return journal.append(key,0,0,len(data),hashlib.sha256(data).hexdigest(),data,'torch-matched')
    with ThreadPoolExecutor(2) as pool:
        results=list(pool.map(arrive,zip(keys,(1,2))))
        assert all(r['state']=='queued' for r in results)
        assert journal.available()['version']==0
        jobs=list(pool.map(api.claim,[journal,journal]))
        assert len({j['owner'] for j in jobs})==2
        assert all(pool.map(lambda j:api.finish(journal,j,numeric(j['block']+1)),jobs))
    checks=[journal.receipt(k)['checks'][0] for k in keys]
    assert sorted(x['accepted'] for x in checks)==[1,2]
    assert sorted(wire.weight(x['lag']) for x in checks)==[32/33,1]
    with pytest.raises(HTTPException) as exc:
        journal.assign('three',0)
    assert exc.value.status_code==410
    with journal.write() as db:
        db.execute('UPDATE pilot SET started=?',(time.time()-86401,))
    assert c.get(ROOT+'/study').status_code==410


def test_bad_update_and_duplicate_cannot_advance(pilot,numeric):
    inbox,c=pilot
    j=api.Journal(inbox)
    data=numeric()
    for key,payload in [('a',data),('b',data),('c',data[:-1]+b'\x00')]:
        j.assign(key,0)
        args=key,0,0,len(payload),hashlib.sha256(payload).hexdigest(),payload,'fla-matched'
        if key=='a':
            assert j.append(*args)['accepted'] is None
        else:
            with pytest.raises(HTTPException):
                j.append(*args)
        assert j.available()['version']==0


def submit(journal,key,data,n=0):
    assignment=journal.assign(key,n)
    assert journal.append(key,n,0,len(data),hashlib.sha256(data).hexdigest(),data,
                          'fla-matched')['state']=='queued'
    return assignment


def test_pending_is_hidden_while_next_turn_runs_and_late_claim_loses(pilot,numeric):
    inbox,c=pilot
    j=api.Journal(inbox)
    token=inbox.issue()
    key=digest(token)
    submit(j,key,numeric())
    old=api.claim(j)
    assert api.renew(j,old)
    assert j.assign(key,1)['history']==[]
    assert j.assign(key,1)['base']==0
    assert c.get(ROOT+'/receipt').status_code==403
    assert j.receipt(digest(inbox.issue()))['checks']==[]
    with pytest.raises(HTTPException):
        j.get(key,1,0)
    with j.write() as db:
        db.execute('UPDATE turns SET until=0')
    j=api.Journal(inbox)
    replacement=api.claim(j)
    assert old['owner']!=replacement['owner']
    assert (old['case'],old['block'],old['base'])==(replacement['case'],replacement['block'],replacement['base'])
    assert not api.renew(j,old) and not api.finish(j,old,numeric())
    assert api.finish(j,replacement,numeric())
    assert not api.finish(j,replacement,numeric())
    assert j.available()['version']==1
    assert j.assign(key,1)['base']==0
    submit(j,key,numeric(2),1)
    job=api.claim(j)
    assert api.finish(j,job,numeric(2))
    t=j.assign(key,2)
    assert t['base']==2 and [wire.weight(x['lag']) for x in t['history']]==[1,32/33]
    assert j.get(key,1,0)==numeric()


@pytest.mark.parametrize('bad_part',['controls','sparse','engram','scale','indices','row'])
def test_whole_packet_gate_rejects_mismatch(pilot,numeric,bad_part):
    inbox,_=pilot
    j=api.Journal(inbox)
    key=digest(inbox.issue())
    good=numeric()
    bad=bytearray(good)
    start=wire.BASE-584
    if bad_part=='controls':
        bad[1000:1000+124*4]=np.full(124,-.00001,dtype='<f4').tobytes()
    elif bad_part=='sparse':
        bad[start+576:start+578]=struct.pack('<e',-.0001)
    elif bad_part=='engram':
        bad[-256:]=bytes([0x77])*256
    elif bad_part=='scale':
        bad[start+576:start+578]=struct.pack('<e',.0006)
    elif bad_part=='indices':
        bad[start:start+512]=np.arange(256,512,dtype='<u2').tobytes()
    elif bad_part=='row':
        bad[wire.BASE:wire.BASE+4]=struct.pack('<I',112)
    submit(j,key,bytes(bad))
    job=api.claim(j)
    assert api.finish(j,job,good)
    result=j.receipt(key)['checks'][0]
    assert result['state']=='rejected' and result['accepted'] is None
    target={'scale':'sparse','indices':'sparse','row':'engram'}.get(bad_part,bad_part)
    assert not result['metrics'][target]['passed']
    assert j.available()['version']==0 and api.claim(j) is None


def test_compare_handles_reordered_and_extra_q4_rows(numeric):
    packet=numeric()
    tail=packet[-264:]
    left=packet[:wire.BASE]+struct.pack('<II',100,101)+tail+tail[:8]+bytes([0xaa])*256
    right=packet[:wire.BASE]+struct.pack('<II',101,100)+left[-264:]+tail
    both=compare(io.BytesIO(left),io.BytesIO(right))
    assert all(r['passed'] and r['cosine']==pytest.approx(1) for r in both.values())
    different=compare(io.BytesIO(packet),io.BytesIO(right))
    assert different['engram']['cosine']==pytest.approx(1/np.sqrt(5))
    assert different['engram']['ratio']==pytest.approx(np.sqrt(5))
    assert not different['engram']['passed']


def test_replay_failure_budget_and_expired_ticket(pilot,numeric):
    inbox,_=pilot
    j=api.Journal(inbox)
    key=digest(inbox.issue())
    submit(j,key,numeric())
    for i in range(api.ATTEMPTS):
        job=api.claim(j)
        assert api.finish(j,job)
    assert api.claim(j) is None
    assert j.receipt(key)['checks'][0]['state']=='failed'
    submit(j,key,numeric(2),1)
    job=api.claim(j)
    with inbox.db() as db:
        db.execute('UPDATE jobs SET expires=0')
    assert api.finish(j,job,numeric(2))
    assert j.available()['version']==0


def test_prefix_safety_and_corrupted_packet(pilot,numeric):
    inbox,_=pilot
    j=api.Journal(inbox)
    key=digest(inbox.issue())
    submit(j,key,numeric())
    job=api.claim(j)
    with pytest.raises(ValueError):
        api.finish(j,job,b'bad')
    assert j.available()['version']==0
    with j.write() as db:
        db.execute('UPDATE parts SET data=?',(numeric(2),))
    with pytest.raises(ValueError,match='Corrupt'):
        api.finish(j,job,numeric())
    assert j.available()['version']==0


def test_long_fla_replay_plans_only_retry_local_failures(tmp_path,numeric):
    from seneca.coordinator.lab_replay_worker import replay_env
    j = api.Journal(Inbox(tmp_path),long=True)
    key = digest(j.inbox.issue())
    j.assign(key,0)
    data = numeric()
    j.append(key,0,0,len(data),hashlib.sha256(data).hexdigest(),data,'fla-tuned')
    for attempt,cap in enumerate(('16','16','24'),1):
        job = api.claim(j)
        assert job['attempt'] == attempt
        assert job['block'] == job['base'] == 0 and not job['history']
        assert job['steps'] == 40 and job['case'] == 'fla-tuned'
        env = replay_env(job,1)
        assert env['HIP_VISIBLE_DEVICES'] == env['CUDA_VISIBLE_DEVICES'] == '1'
        assert env.get('SENECA_DESKTOP_CAP') == cap
        assert env.get('SENECA_VERIFIER_FP32_MOMENTS') == ('1' if attempt > 1 else None)
        assert api.finish(j,job, None if attempt<3 else data)
    assert j.available()['version'] == 1
    for other in (dict(steps=8,case='fla-tuned'),dict(case='fla-tuned'),
                  dict(steps=40,case='torch-tuned'),dict(steps=40,case='fla-matched')):
        assert replay_env(dict(other,attempt=2),0) == dict(HIP_VISIBLE_DEVICES='0', CUDA_VISIBLE_DEVICES='0')


def test_long_replay_never_relaxes_centroid_or_retries_a_mismatch(tmp_path,numeric):
    j = api.Journal(Inbox(tmp_path),long=True)
    key = digest(j.inbox.issue())
    j.assign(key,0)
    def upload(data):
        return j.append(key,0,0,len(data),hashlib.sha256(data).hexdigest(),data,'fla-tuned')
    # One FP16 centroid from a failed 40-step verifier replay.
    with pytest.raises(HTTPException) as exc:
        upload(numeric(0.0102386474609375 / .0001))
    assert exc.value.status_code == 422 and api.claim(j) is None
    assert upload(numeric())['state'] == 'queued'
    assert api.finish(j,api.claim(j))  # A local encode failure.
    job = api.claim(j)
    assert job['attempt'] == 2 and api.finish(j,job,numeric(-1))
    result = j.receipt(key)['checks'][0]
    assert result['state'] == 'rejected' and not result['metrics']['sparse']['passed']
    assert api.claim(j) is None and j.available()['version'] == 0


def test_replay_busy_gpu_does_not_consume_attempts(tmp_path,numeric,monkeypatch):
    from seneca.coordinator import lab_replay_worker as worker
    j = api.Journal(Inbox(tmp_path),long=True)
    key = digest(j.inbox.issue())
    submit(j,key,numeric())
    devices = [(0,'busy'),(1,'free')]
    handles = []
    def lock(handle):
        handles.append(handle)
        return handle.name.endswith('gpu1.lock')
    monkeypatch.setattr(worker,'try_lock',lock)
    monkeypatch.setattr(worker,'idle',lambda _:False)
    def run(ready):
        return worker.once(j,devices,compute,time.monotonic()+10,api,locks=tmp_path,ready=ready)
    seen = []
    def compute(job,index,path,check):
        seen.append((job['attempt'],index,handles[-1].closed))
        return numeric()
    assert not run({0,1})  # Second card became busy between samples.
    monkeypatch.setattr(worker,'idle',lambda _:True)
    for _ in range(api.ATTEMPTS+1):
        assert not run({0})  # Idle but locked by another process.
    assert not seen and j.receipt(key)['checks'][0]['state']=='queued'
    assert run({0,1})
    assert seen == [(1,1,False)] and all(h.closed for h in handles)
    assert j.available()['version']==1


def test_replay_diagnostic_keeps_only_safe_stage_and_status(capsys):
    from seneca.coordinator.lab_replay_worker import check_result
    job = dict(block=7, owner='private-owner', sha='private-digest')
    check_result(dict(status='ok', backend='ROCM'), job, 0)
    assert not capsys.readouterr().out
    for data, expected in [
        (dict(status='failed', phase='encode'), 'phase=encode status=failed'),
        (dict(status='ok', backend='CUDA'), 'phase=unknown status=unexpected_backend'),
        (dict(status='centroid_outlier',phase='encode'), 'phase=encode status=centroid_outlier'),
        (dict(status='retry_memory',phase='optimizer'), 'phase=optimizer status=retry_memory'),
        (dict(status='private-message', phase='private-trace'), 'phase=unknown status=unknown'),
    ]:
        with pytest.raises(RuntimeError, match='GPU recomputation failed'):
            check_result(data, job, 1)
        assert capsys.readouterr().out.strip() == f"GPU replay failed gpu=1 block=7 {expected}"


def test_full_worker_reassignment_and_blind_three_block_replay(pilot,numeric,monkeypatch,tmp_path):
    from seneca.coordinator import lab_replay_worker as worker
    import json
    inbox,_ = pilot
    journal=api.Journal(inbox)
    key=digest(inbox.issue())
    devices=[(0,None),(1,None)]
    monkeypatch.setattr(worker,'idle',lambda _:True)
    attempts=[]

    def compute(job,index,path,check):
        check()
        attempts.append((job['block'],index))
        if len(attempts)==1:
            raise TimeoutError('First device interrupted')
        folder=tmp_path/f"verifier-{job['block']}"
        folder.mkdir()
        worker.FullReplay(journal,job).prepare(folder)
        spec=json.loads((folder/'pilot.json').read_text('ascii'))
        assert spec==dict(block=job['block'],history=job['history'])
        assert len(spec['history'])==job['base']
        expected={f'{v}.bin' for v in range(1,job['base']+1)}
        assert {file.name for file in folder.iterdir()}==expected|{'pilot.json'}
        for v in range(1,job['base']+1):
            assert (folder/f'{v}.bin').read_bytes()==numeric(3-v)
        return numeric(job['block']+1)

    def verify():
        assert worker.once(journal,devices,compute,time.monotonic()+30,api)
    submit(journal,key,numeric())
    verify()
    assert journal.available()['version']==0
    submit(journal,key,numeric(2),1)
    verify()  # Fresh work takes priority over a retry.
    assert attempts==[(0,0),(1,1)]
    verify()
    assert [row['lag'] for row in journal.receipt(key)['checks']]==[1,0]
    assert journal.available()['version']==2
    submit(journal,key,numeric(3),2)
    verify()
    assert journal.available()['version']==3 and api.claim(journal) is None


def test_long_study_102_versions_restart_and_receipts(tmp_path,numeric,monkeypatch):
    from pathlib import Path
    from seneca.coordinator import lab_replay_worker as worker
    inbox = Inbox(tmp_path)
    j=api.Journal(inbox,long=True)
    old=api.Journal(inbox)
    monkeypatch.setattr(api,'SNAP_BYTES',12)
    opts={'telemetry':{'logs':False,'metrics':False,'tracing':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**opts)
    app.include_router(api.routes(inbox,long=True))
    root=ROOT+'-long'
    with TestClient(app) as c:
        spec=c.get(root+'/study').json()
        assert spec['version']==0 and spec['spec']['steps']==40 and spec['spec']['versions']==102
        first=None
        for n in range(102):
            if n%3==0:
                ticket=inbox.issue()
                auth={'Authorization':'Bearer '+ticket}
                first=first or auth
            if n and n%16==0:
                # The worker may still be saving the next snapshot. No gaps in the prefix.
                pending=j.assign(digest(inbox.issue()),0)
                assert pending['base']==n-1
                raw=bytes([n])*12
                j.snap_path(n).write_bytes(raw)
                with j.write() as db:
                    db.execute('INSERT INTO snapshots VALUES(?,?)',(n,hashlib.sha256(raw).hexdigest()))
                j=api.Journal(inbox,long=True)
                assert c.get(f'{root}/snapshot/{n}/0',headers=first).status_code==403
            turn=n%3
            a=c.post(f'{root}/turn/{turn}',headers=auth).json()
            assert a['base']==n and len(a['history'])==n%16
            assert [v['version'] for v in a['history']]==list(range(n-n%16+1,n+1))
            if n>=16:
                v=n-n%16
                assert a['snapshot']['version']==v
                assert c.get(f'{root}/snapshot/{v}/0',headers=auth).content==bytes([v])*12
            data=numeric(1+n/2)
            headers={**auth,'X-Pilot-Epoch':a['epoch'],'X-Packet-Size':str(len(data)),
                'X-Packet-SHA256':hashlib.sha256(data).hexdigest(),'X-Seneca-Profile':'fla-tuned'}
            assert c.put(f'{root}/turn/{turn}/0',headers=headers,content=data).json()['state']=='queued'
            job=api.claim(j)
            assert job['steps']==40 and job['snapshot']==a['snapshot']
            if n==17:
                dest=Path(tmp_path)/'test-worker'
                dest.mkdir()
                worker.FullReplay(j,job).prepare(dest)
                assert (dest/'snapshot.bf16').read_bytes()==bytes([16])*12
                assert (dest/'17.bin').read_bytes()==numeric(9)
            assert api.finish(j,job,data)
            assert j.receipt(digest(ticket))['checks'][-1]['accepted']==n+1
        assert j.available()['version']==102 and old.available()['version']==0
        assert c.post(root+'/turn/0',headers={'Authorization':'Bearer '+inbox.issue()}).status_code==410


def test_legacy_rotation_preserves_receipts_and_epoch(tmp_path,numeric):
    inbox=Inbox(tmp_path)
    legacy=api.Legacy(inbox)
    original=legacy.current()
    k=digest(inbox.issue())
    old=legacy.assign(k,0)
    for i in range(6):
        key=k if i==0 else digest(inbox.issue())
        legacy.assign(key,0)
        submit(original,key,numeric(i+1))
        assert api.finish(original,api.claim(original),numeric(i+1))
    other=digest(inbox.issue())
    new=legacy.assign(other,0)
    assert new['base']==0 and new['epoch']!=old['epoch']
    legacy=api.Legacy(inbox)
    assert legacy.lookup(k).receipt(k)['checks'][0]['accepted']==1
    assert legacy.lookup(other).available()['version']==0
    assert legacy.lookup(other).spec['steps']==8
    with pytest.raises(HTTPException):
        legacy.lookup(other).get(other,1,0)


def test_long_data_windows_stay_in_bounds_and_preserve_legacy(monkeypatch):
    from pathlib import Path
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts/crowd_lab/kit'))
    monkeypatch.setitem(sys.modules,'full_wire',wire)
    from full_gpu import window_indices
    for block in range(24):
        assert list(window_indices(block,8))==list(range(16+block*8,24+block*8))
    windows=[w for n in range(204) for w in window_indices(n,40)]
    assert len(windows)==204*40 and min(windows)==16 and max(windows)==599
    assert len(set(windows[:584]))==584
    assert windows[0:40]!=windows[584:624]
    for b,n in ((204,40),(-1,40),(24,8),(2,32)):
        with pytest.raises(ValueError):
            window_indices(b,n)


@pytest.mark.parametrize('tuned',[False,True])
def test_packaged_extended_client_uses_same_three_blocks(tmp_path,numeric,monkeypatch,tuned):
    import importlib
    from pathlib import Path
    import sys
    import json
    harness=Path(__file__).parents[1]/'scripts/crowd_lab'
    monkeypatch.syspath_prepend(str(harness))
    monkeypatch.syspath_prepend(str(harness/'kit'))
    monkeypatch.setitem(sys.modules,'full_wire',wire)
    monkeypatch.delitem(sys.modules,'full_client',raising=False)
    client=importlib.import_module('full_client')
    import benchmark
    report=dict(selected='fla-tuned',trials={'fla-tuned':dict(resident=7,serial=True,head=False,
                chunk=128,offload=False,budget_mib=6144,peak_mib=4416)})
    monkeypatch.setattr(benchmark,'calibrate',lambda *args:report)
    import tune
    comparisons=[]
    def choose(path,launch,case):
        assert case=='fla-tuned'
        with j.write() as db:
            assert db.execute('select count(*) from turns').fetchone()[0]==0
        comparisons.append(case)
        return dict(plan=tune.candidate(report['trials'][case]),extra={'SENECA_PAIR_KEY':'local'})
    monkeypatch.setattr(tune,'compare',choose)
    inbox=Inbox(tmp_path/'inbox')
    j=api.Journal(inbox,long=True)
    ticket=inbox.issue()
    root=tmp_path/'client'
    root.mkdir()
    (root/'session.token').write_text(ticket)
    events=[]
    launched=[]
    opts={'telemetry':{'logs':False,'metrics':False,'tracing':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**opts)
    app.include_router(api.routes(inbox,long=True))
    with TestClient(app) as c:
        class Opener:
            def open(self,req,timeout):
                assert req.full_url.startswith(client.SITE+'/full-long/')
                res=c.request(req.method,req.full_url[len(client.SITE)-len('/v1/lab'):],
                              headers=dict(req.header_items()),content=req.data)
                assert res.status_code==200,res.status_code
                return io.BytesIO(res.content)
        monkeypatch.setattr(client.urllib.request,'build_opener',lambda *args:Opener())
        def launch(dest,n,case,relay,**kwargs):
            assert n==40 and case=='fla-tuned'
            if tuned:
                assert kwargs['tuning']['mode']=='candidate'
                assert kwargs['extra']=={'SENECA_PAIR_KEY':'local'}
            else:
                assert not kwargs
            relay.prepare(dest)
            spec=json.loads((dest/'pilot.json').read_text())
            assert spec['block']==len(launched)
            assert len(spec['history'])==len(launched)
            launched.append(n)
            (dest/'packet.bin').write_bytes(numeric(len(launched)))
            return dict(status='ok')
        def event(name,**d):
            events.append((name,d))
            if name=='submitted':
                job=api.claim(j)
                assert job['steps']==40 and job['block']==len(launched)-1
                assert api.finish(j,job,numeric(len(launched)))
        client.available()
        client.participate(root,ticket,launch,lambda:None,event,tune_memory=tuned)
        assert len(comparisons)==int(tuned)
        assert events[-1][0]=='full_checks' and events[-1][1]['accepted']==3
        assert (root/'finished').is_file() and launched==[40]*3
        assert j.available()['version']==3


@pytest.fixture
def peer_lab(tmp_path,monkeypatch):
    from seneca.coordinator import lab_peers
    monkeypatch.setenv('SENECA_LAB_PEER_CHECKS','1')
    # Production capacity, miniature packets. CI disks do not need space for 96 real returns.
    from types import SimpleNamespace
    monkeypatch.setattr(api.shutil,'disk_usage',lambda path:SimpleNamespace(free=64*2**30))
    inbox=Inbox(tmp_path/'pilot',public=True,slots=96)
    opts={'telemetry':{'logs':False,'metrics':False,'tracing':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**opts)
    app.include_router(api.routes(inbox,long=True))
    journal=api.Journal(inbox,long=True)
    with TestClient(app) as c:
        class Pilot:
            j=journal
            http=c
            base=ROOT+'-long'
            def user(self,network,backend='ROCM',case='fla-tuned'):
                ticket=inbox.issue(network,kind='async')
                return {'Authorization':'Bearer '+ticket,'X-Seneca-Peer':lab_peers.PROTOCOL,
                        'X-Seneca-Backend':backend,'X-Seneca-Profile':case,'X-Seneca-Memory':'large',
                        'X-Seneca-Trainer':TRAINER_460}
            def assign(self,h,n=0):
                return c.post(f'{self.base}/turn/{n}',headers=h)
            def send(self,h,data,n=0,pos=0):
                return c.put(f'{self.base}/turn/{n}/{pos}',headers={**h,'X-Pilot-Epoch':journal.epoch,
                    'X-Packet-SHA256':hashlib.sha256(data).hexdigest(),'X-Packet-Size':str(len(data))},
                    content=data[pos:pos+wire.LONG['part']])
            def checks(self,h):
                return c.get(self.base+'/receipt',headers=h).json()['checks']
            def beat(self,h):
                return c.post(self.base+'/peer/0/heartbeat',headers={**h,'X-Pilot-Epoch':journal.epoch})
        yield Pilot()


@pytest.mark.parametrize('device,profile',[('CUDA','fla-tuned'),('ROCM','torch-tuned'),('CUDA','torch-lean')])
def test_peer_blind_replay_exactly_once(peer_lab,numeric,device,profile):
    lab=peer_lab
    a,b=lab.user('a'),lab.user('b',device,profile)
    first=lab.assign(a).json()
    assert first['role']=='producer'
    assert lab.send(a,numeric()).json()['state']=='queued'
    # The producer immediately continues. Even a different ticket on the same origin cannot review.
    assert lab.assign(a,1).json()['block']==1
    assert lab.assign(lab.user('a','CUDA')).json()['role']=='producer'
    assert lab.assign(lab.user('c')).json()['role']=='producer'
    assert api.claim(lab.j) is None
    review=lab.assign(b).json()
    assert review['role']=='reviewer' and review['sha'] is None and review['offset']==0
    assert all(first[k]==review[k] for k in ('block','base','epoch','history','snapshot'))
    assert lab.http.get(lab.base+'/packet/1/0',headers=b).status_code==403
    assert not lab.j.available()['version'] and api.claim(lab.j) is None
    assert lab.beat(b).json()=={'active':True} and lab.beat(a).status_code==409
    assert lab.send(dict(b,**{'X-Seneca-Profile':'torch-production'}),numeric()).status_code==400
    assert lab.send(b,numeric()).json()['state']=='matched'
    assert lab.send(b,numeric()).json()['state']=='matched'
    assert lab.checks(a)[0]['accepted']==1 and lab.checks(b)[0]['accepted'] is None
    assert lab.checks(b)[0]['state']=='matched' and lab.j.available()['version']==1
    assert set(lab.checks(a)[0]['metrics'])=={'spk3','engram','controls','sparse','all'}
    with lab.j.write() as db:
        assert db.execute('SELECT count(*) FROM parts WHERE id<0').fetchone()[0]==0
        assert db.execute('SELECT count(*) FROM turns WHERE version IS NOT NULL').fetchone()[0]==1
    assert lab.assign(b,1).json()['block']==4
    assert lab.http.get(lab.base+'/packet/1/0',headers=b).content==numeric()


def test_peer_reassign_after_dropout_then_local(peer_lab,numeric,monkeypatch):
    from seneca.coordinator import lab_peers
    lab=peer_lab
    a,b,c=lab.user('a'),lab.user('b','CUDA'),lab.user('c','CUDA')
    clock=[time.time()]
    monkeypatch.setattr(time,'time',lambda:clock[0])
    lab.assign(a)
    lab.send(a,numeric())
    assert lab.assign(b).json()['role']=='reviewer'
    clock[0]+=lab_peers.LEASE-1
    assert lab.beat(b).status_code==200
    clock[0]+=2
    assert lab.checks(a)[0]['state']=='running'
    clock[0]+=lab_peers.LEASE
    assert lab.beat(b).status_code==409
    assert lab.send(b,numeric()).status_code==409
    assert api.claim(lab.j) is None
    assert lab.checks(b)[0]['state']=='failed'
    assert lab.assign(lab.user('b','CUDA')).json()['role']=='producer'
    assert lab.assign(c).json()['role']=='reviewer'
    clock[0]+=lab_peers.LEASE+1
    job=api.claim(lab.j)
    assert job['block']==0 and job['attempt']==1
    assert lab.send(c,numeric()).json()['state']=='failed'
    assert api.finish(lab.j,job,numeric()) and lab.j.available()['version']==1


def test_disagreement_requires_trusted_replay(peer_lab,numeric):
    lab=peer_lab
    a,b=lab.user('a'),lab.user('b','CUDA')
    lab.assign(a)
    lab.send(a,numeric())
    lab.assign(b)
    assert lab.send(b,numeric(-1)).json()['state']=='disputed'
    assert lab.j.available()['version']==0 and lab.checks(a)[0]['state']=='queued'
    assert lab.assign(lab.user('c','CUDA')).json()['role']=='producer'
    job=api.claim(lab.j)
    assert job['attempt']==1 and job['case']=='fla-tuned'
    assert api.finish(lab.j,job,numeric())
    assert lab.j.available()['version']==1 and lab.checks(a)[0]['state']=='accepted'


def test_peer_lease_expiring_during_comparison(peer_lab,numeric,monkeypatch):
    lab=peer_lab
    a,b=lab.user('a'),lab.user('b','CUDA')
    lab.assign(a)
    lab.send(a,numeric())
    lab.assign(b)
    def delayed(x,y):
        with lab.j.write() as db:
            db.execute("UPDATE turns SET until=0 WHERE state='running'")
        return compare(x,y)
    monkeypatch.setattr(api,'compare',delayed)
    assert lab.send(b,numeric()).json()['state']=='failed'
    assert lab.checks(a)[0]['state']=='queued'
    assert lab.j.available()['version']==0


def test_peer_grace_and_consent(peer_lab,numeric,monkeypatch):
    from seneca.coordinator import lab_peers
    lab=peer_lab
    a=lab.user('a')
    assert lab.http.get(lab.base+'/study').json()['peers']==lab_peers.PROTOCOL
    assert lab.assign({**a,'X-Seneca-Backend':'bogus'}).status_code==400
    assert lab.assign({**a,'X-Seneca-Profile':'torch-production'}).status_code==400
    lab.assign(a)
    lab.send(a,numeric())
    now=time.time()+lab_peers.WAIT+1
    monkeypatch.setattr(time,'time',lambda:now)
    assert lab.assign(lab.user('b','CUDA')).json()['role']=='producer'
    assert api.claim(lab.j)['block']==0
    monkeypatch.delenv('SENECA_LAB_PEER_CHECKS')
    assert 'peers' not in lab.http.get(lab.base+'/study').json()
    c=lab.user('c')
    assert lab.assign(c).status_code==409
    del c['X-Seneca-Peer']
    assert 'role' not in lab.assign(c).json()
    assert lab.send(c,numeric(2)).status_code==200
    assert api.claim(lab.j)['block']==2


def test_peer_assignment_and_comparison_races(peer_lab,numeric):
    lab=peer_lab
    a=lab.user('a')
    lab.assign(a)
    lab.send(a,numeric())
    peers=[lab.user('b','CUDA'),lab.user('c','CUDA')]
    with ThreadPoolExecutor(2) as pool:
        roles=[r.json()['role'] for r in pool.map(lab.assign,peers)]
        assert sorted(roles)==['producer','reviewer']
        b=peers[roles.index('reviewer')]
        results=list(pool.map(lambda h:lab.send(h,numeric()).json()['state'],[b,b]))
    assert 'matched' in results and set(results)<={'comparing','matched'}
    assert lab.j.available()['version']==1


def test_old_prefix_and_late_peer(peer_lab,numeric):
    lab=peer_lab
    a,b=lab.user('a'),lab.user('b','CUDA')
    legacy=lab.user('other')
    del legacy['X-Seneca-Peer']
    lab.assign(legacy)
    lab.send(legacy,numeric(1))
    api.finish(lab.j,api.claim(lab.j),numeric(1))
    origin=lab.assign(a).json()
    lab.send(a,numeric(2))
    lab.assign(legacy,1)
    lab.send(legacy,numeric(3),1)
    api.finish(lab.j,api.claim(lab.j),numeric(3))
    review=lab.assign(b).json()
    assert review['history']==origin['history'] and review['base']==1
    assert lab.http.get(lab.base+'/packet/2/0',headers=b).status_code==403
    assert lab.send(b,numeric(2)).json()['state']=='matched'
    assert lab.checks(a)[0]['lag']==1 and lab.j.available()['version']==3


def test_peer_102_updates_use_102_blocks_across_restarts(peer_lab,numeric,monkeypatch):
    lab=peer_lab
    monkeypatch.setattr(api,'SNAP_BYTES',12)
    for n in range(102):
        if n%3==0:
            a,b=lab.user('source'+str(n)),lab.user('reviewer'+str(n),'CUDA','torch-lean')
        if n and n%16==0:
            with lab.j.write() as db:
                raw=bytes([n])*12
                lab.j.snap_path(n).write_bytes(raw)
                db.execute('INSERT INTO snapshots VALUES(?,?)',(n,hashlib.sha256(raw).hexdigest()))
            lab.j=api.Journal(lab.j.inbox,long=True)
        turn=n%3
        first=lab.assign(a,turn).json()
        assert first['block']==first['base']==n
        data=numeric(1+n/2)
        assert lab.send(a,data,turn).json()['state']=='queued'
        second=lab.assign(b,turn).json()
        assert second['role']=='reviewer'
        assert all(first[k]==second[k] for k in ('block','base','snapshot','history'))
        assert lab.send(b,data,turn).json()['state']=='matched'
        assert lab.j.available()['version']==n+1
    assert lab.assign(lab.user('late')).status_code==410
    with lab.j.write() as db:
        assert db.execute('SELECT count(*) FROM turns WHERE id>0').fetchone()[0]==102
        assert db.execute('SELECT count(*) FROM turns WHERE id<0 AND version IS NULL').fetchone()[0]==102
        assert db.execute('SELECT count(*) FROM parts WHERE id<0').fetchone()[0]==0


def test_peer_resume_partial_upload_and_changed_identity(peer_lab,numeric,monkeypatch):
    lab=peer_lab
    a,b=lab.user('a'),lab.user('b')
    b['X-Seneca-Memory']='small'
    lab.assign(a)
    lab.send(a,numeric())
    monkeypatch.setitem(wire.LONG,'part',2048)
    assert lab.assign(b).json()['role']=='reviewer'
    assert lab.send(b,numeric()).json()['offset']==2048
    assert lab.assign(dict(b,**{'X-Seneca-Memory':'large'})).status_code==409
    assert lab.assign(dict(b,**{'X-Seneca-Trainer':'0'*40})).status_code==409
    assert lab.assign(b).json()['offset']==2048
    assert lab.send(b,numeric(2),pos=2048).status_code==409
    assert lab.send(b,numeric(),pos=2048).json()['state']=='matched'
    assert lab.j.available()['version']==1


def test_peer_mixed_profile_preference_and_last_version(peer_lab,numeric,monkeypatch):
    lab=peer_lab
    monkeypatch.setitem(wire.LONG,'versions',1)
    # Both producers start before either packet is available.
    a,b,c,d=lab.user('a'),lab.user('b','CUDA'),lab.user('c','ROCM','torch-tuned'),lab.user('d','CUDA','torch-tuned')
    lab.assign(a)
    lab.assign(b)
    lab.send(a,numeric())
    lab.send(b,numeric(2))
    assert lab.assign(c).json()['block']==1
    assert lab.assign(d).json()['block']==0
    assert lab.send(c,numeric(2)).json()['state']=='matched'
    assert lab.send(d,numeric()).json()['state']=='closed'
    assert lab.j.available()['version']==1 and lab.checks(a)[0]['state']=='closed'


@pytest.mark.parametrize('device,case,precision',[
    ('ROCM','torch-lean','bf16'), ('CUDA','torch-fp32','fp32'),
    ('MPS','torch-mps','fp32'), ('CPU','torch-cpu','fp32')])
def test_packaged_peer_mode_uses_independent_worker(peer_lab,tmp_path,numeric,monkeypatch,device,case,precision):
    monkeypatch.setenv('SENECA_LAB_MIXED_PRECISION','1')
    import importlib
    from pathlib import Path
    import sys
    from types import SimpleNamespace
    harness=Path(__file__).parents[1]/'scripts/crowd_lab'
    monkeypatch.syspath_prepend(str(harness))
    monkeypatch.syspath_prepend(str(harness/'kit'))
    monkeypatch.setitem(sys.modules,'full_wire',wire)
    monkeypatch.delitem(sys.modules,'full_client',raising=False)
    client=importlib.import_module('full_client')
    lab=peer_lab
    class Opener:
        def open(self,req,timeout):
            assert req.full_url.startswith(client.SITE+'/full-long/')
            res=lab.http.request(req.method,lab.base+req.full_url.split('/full-long')[1],
                                 headers=dict(req.header_items()),content=req.data)
            assert res.status_code==200,res.status_code
            return io.BytesIO(res.content)
    monkeypatch.setattr(client.urllib.request,'build_opener',lambda *args:Opener())
    client.available(peer=True)
    with monkeypatch.context() as disabled:
        disabled.delenv('SENECA_LAB_PEER_CHECKS')
        with pytest.raises(client.PeerUnavailable):
            client.available(peer=True)
        client.available()
    def participant(network,backend,case):
        ticket=lab.user(network,backend,case)['Authorization'].split()[1]
        cache=SimpleNamespace(peer_backend=backend,memory_tier='medium',
                              quick=lambda *a,**kw:case,remember=lambda *a:None)
        events=[]
        def launch(dest,n,profile,relay,**kwargs):
            if network=='second':
                kwargs['progress_check']()
            assert n==40 and profile==case
            assert relay.assignment['sha'] is None and relay.assignment['block']==0
            assert relay.assignment['history']==[]
            relay.prepare(dest)
            (dest/'packet.bin').write_bytes(numeric())
            return dict(status='ok',backend=backend,kernel=profile.split('-')[0],
                        precision='bf16' if network=='first' else precision,steps=n)
        root=tmp_path/network
        placement=client.AsyncPlan(root,launch,lambda:None,cache=cache,optimize=False,direct=True)
        client.submit_turn(root,ticket,0,launch,lambda:None,
                           lambda name,**d:events.append((name,d)),placement=placement)
        assert events[0]==('peer_role',dict(phase='producer' if network=='first' else 'reviewer'))
        return ticket
    a=participant('first','CUDA','fla-tuned')
    assert client.read_checks(a,count=1)['phase']=='P'
    b=participant('second',device,case)
    assert client.read_checks(b,count=1)['phase']=='V'
    assert client.read_checks(a,count=1)['phase']=='A'
    assert lab.j.available()['version']==1
    with lab.j.write() as db:
        row=db.execute('SELECT * FROM lab_peer_rates').fetchone()
        assert (row['producer'],row['reviewer'])==('CUDA',device)
        assert (row['producer_precision'],row['reviewer_precision'])==('bf16',precision)
        assert row['pass_percent']==100 and row['matches']==1 and row['disputes']==0
        assert 'actor' not in row.keys() and 'client' not in row.keys()


def test_precision_restriction_and_same_precision_replay(peer_lab,numeric,monkeypatch):
    lab=peer_lab
    monkeypatch.delenv('SENECA_LAB_MIXED_PRECISION',raising=False)
    a=lab.user('a','CPU','torch-cpu')
    lab.assign(a)
    lab.send(a,numeric())
    assert lab.assign(lab.user('b','ROCM')).json()['role']=='producer'
    b=lab.user('c','MPS','torch-mps')
    assert lab.assign(b).json()['role']=='reviewer'
    with lab.j.write() as db:
        r=db.execute('SELECT * FROM lab_peer_rates').fetchone()
        assert r['pending']==1 and r['pass_percent'] is None
    assert lab.send(b,numeric(-1)).json()['state']=='disputed'
    assert lab.j.available()['version']==0
    job=api.claim(lab.j)
    assert job['case']=='torch-cpu'
    assert api.finish(lab.j,job,numeric())
    with lab.j.write() as db:
        r=db.execute('SELECT * FROM lab_peer_rates').fetchone()
        assert r['disputes']==1 and r['pass_percent']==0 and r['matches']==0


@pytest.mark.parametrize('device,case',[
    ('CPU','fla-tuned'),('MPS','torch-fp32'),('CUDA','torch-mps'),
    ('CUDA','torch-production'),('ROCM','torch-cpu'),('OTHER','torch-tuned')])
def test_peer_refuses_invalid_device_profiles(peer_lab,device,case):
    assert peer_lab.assign(peer_lab.user('bad',device,case)).status_code==400


@pytest.mark.parametrize('case',['torch-fp32','torch-mps','torch-cpu'])
def test_fp32_replay_preserves_precision_on_local_failure(case):
    from seneca.coordinator.lab_replay_worker import replay_env
    for attempt in (1,2,3):
        env=replay_env(dict(steps=40,case=case,attempt=attempt),1)
        assert env['SENECA_DESKTOP_CAP']=='24'
        assert env['HIP_VISIBLE_DEVICES']==env['CUDA_VISIBLE_DEVICES']=='1'
        assert env.get('SENECA_VERIFIER_FP32_MOMENTS')==('1' if attempt>1 else None)


def test_replay_requires_actual_fp32_for_portable_profiles():
    from seneca.coordinator.lab_replay_worker import check_result
    job=dict(case='torch-mps',steps=40,block=3)
    result=dict(status='ok',backend='ROCM',kernel='torch',precision='fp32',steps=40)
    check_result(result,job,1)
    for change in (dict(precision='bf16'),dict(kernel='fla'),dict(steps=16)):
        with pytest.raises(RuntimeError):
            check_result(dict(result,**change),job,1)
