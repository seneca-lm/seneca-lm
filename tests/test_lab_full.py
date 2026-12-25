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
from seneca.coordinator.lab_intake import Inbox, digest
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
