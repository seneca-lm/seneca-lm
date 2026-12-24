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
    header = struct.pack('<4sf',b'SPK3',1.)+layout+bytes(124*4)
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
            'X-Packet-SHA256':hashlib.sha256(data).hexdigest()},content=data[offset:offset+2048])
    for version,h in enumerate((a,b),1):
        data = numeric(version)
        assert put(h,data,0).json()['offset']==2048
        assert turn(h,0).json()['offset']==2048
        assert put(h,data,0).status_code==409
        assert put(h,numeric(version+1),2048).status_code==409
        result = put(h,data,2048).json()
        assert result['accepted']==version and result['weight']==32/(31+version)
        assert put(h,data,2048).json()['accepted']==version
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
    for key in ('one','two'):
        journal.assign(key,0)
    def arrive(pair):
        key,n=pair
        data=numeric(n)
        return journal.append(key,0,0,len(data),hashlib.sha256(data).hexdigest(),data)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(arrive,[('one',1),('two',2)]))
    assert sorted(x['accepted'] for x in results)==[1,2]
    assert sorted(x['weight'] for x in results)==[32/33,1]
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
        args=key,0,0,len(payload),hashlib.sha256(payload).hexdigest(),payload
        if key=='a':
            assert j.append(*args)['accepted']==1
        else:
            with pytest.raises(HTTPException):
                j.append(*args)
        assert j.available()['version']==1
