import inspect
import hashlib
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from seneca.coordinator.lab_intake import Inbox, PART, LIMIT, routes, STUDY
from seneca.coordinator.lab_worker import once, cleanup


@pytest.fixture
def lab(tmp_path):
    inbox=Inbox(tmp_path/'inbox',public=True,slots=4)
    options={'telemetry':{'tracing':False,'metrics':False,'logs':False}} if 'telemetry' in inspect.signature(FastAPI.__init__).parameters else {}
    app=FastAPI(**options)
    app.include_router(routes(inbox,'local-test'))
    with TestClient(app) as c:
        yield c,inbox


def enroll(c):
    return c.post('/v1/lab/join',headers={'X-Seneca-Study':STUDY})


def auth(ticket):
    return {'Authorization':'Bearer '+ticket}


@pytest.mark.parametrize('policy,expected',[(None,False),('unknown',False),('summary-v1',True)])
def test_authenticated_final_part_only(lab,policy,expected):
    c,store=lab
    ticket=enroll(c).json()['ticket']
    first=b'x'*PART
    headers={**auth(ticket),'X-Result-Size':str(PART+1),'X-Part-Offset':'0',
             'X-Result-Sha256':hashlib.sha256(first+b'y').hexdigest(),
             'X-Seneca-Publication':'summary-v1'}
    assert 'publication' not in c.put('/v1/lab/part',headers=headers,content=first).json()
    headers['X-Part-Offset']=str(PART)
    if policy is None:
        headers.pop('X-Seneca-Publication')
    else:
        headers['X-Seneca-Publication']=policy
    assert c.put('/v1/lab/part',headers=headers,content=b'y').status_code==200
    assert ('publication' in c.get('/v1/lab/receipt',headers=auth(ticket)).json())==expected
    assert c.put('/v1/lab/part',headers=headers,content=b'y').status_code==409
    with store.db() as db:
        assert db.execute('SELECT count(*) FROM lab_publication').fetchone()[0]==int(expected)


def send(c,ticket,pos,data,full):
    headers={**auth(ticket),'X-Part-Offset':str(pos),'X-Result-Size':str(len(full)),
             'X-Result-Sha256':hashlib.sha256(full).hexdigest()}
    return c.put('/v1/lab/part',headers=headers,content=data)


def test_study_serves_only_supported_trainers(lab):
    from seneca.coordinator.lab_intake import ASSIGNMENT,TRAINER_455,TRAINER_460
    c,_=lab
    url='/v1/lab/study'
    old=c.get(url).json()
    assert old['assignment']==ASSIGNMENT
    for trainer in (TRAINER_455,TRAINER_460):
        response=c.get(url,headers={'X-Seneca-Trainer':trainer})
        assert response.json()==dict(old,assignment=dict(ASSIGNMENT,client=trainer))
    assert c.get(url,headers={'X-Seneca-Trainer':'unknown'}).status_code==400
    assert c.get(url).json()==old


def test_limited_enrollment_and_private_receipt(lab):
    c,inbox=lab
    assert c.get('/v1/lab/study').json()['access']=='open'
    assert c.post('/v1/lab/join').status_code==400
    ticket=enroll(c).json()['ticket']
    assert len(ticket)==43 and c.get('/v1/lab/receipt',headers=auth(ticket)).json()['state']=='waiting'
    assert c.get('/v1/lab/receipt').status_code==403
    assert c.get('/v1/lab/receipt',headers=auth('a'*43)).status_code==403
    assert enroll(c).status_code==200 and enroll(c).status_code==429
    assert ticket.encode() not in (inbox.home/'jobs.sqlite3').read_bytes()
    inbox.public=False
    assert enroll(c).status_code==403


def test_resume_duplicate_and_isolation(lab):
    c,inbox=lab
    t1,t2=[enroll(c).json()['ticket'] for _ in range(2)]
    full=b'x'*PART+b'end'
    assert send(c,t1,0,full[:PART],full).json()['offset']==PART
    assert send(c,t1,0,full[:PART],full).status_code==409
    assert send(c,t1,PART,b'end',full[:-1]+b'0').status_code==409
    assert send(c,t2,PART,b'end',full).status_code==409
    assert c.get('/v1/lab/receipt',headers=auth(t2)).json()['offset']==0
    assert send(c,t1,PART,b'end',full).json()['state']=='queued'
    with inbox.db() as db:
        first,last=db.execute('SELECT first_part,last_part FROM arrivals').fetchone()
        assert first<=last
    assert send(c,t1,PART,b'end',full).status_code==409
    path=inbox.path(hashlib.sha256(t1.encode()).hexdigest())/'data.zip'
    assert path.read_bytes()==full
    assert c.get('/v1/lab/part',headers=auth(t1)).status_code==405


def test_reject_oversize_and_wrong_hash(lab,tmp_path):
    c,inbox=lab
    token=enroll(c).json()['ticket']
    assert send(c,token,0,b'123',b'1234').status_code==400
    assert send(c,token,0,b'a'*(PART+1),b'a'*(PART+1)).status_code==413
    assert c.put('/v1/lab/part',headers={**auth(token),'X-Part-Offset':'0',
        'X-Result-Size':str(LIMIT+1)},content=b'0').status_code==413
    assert send(c,token,0,b'bad',b'zip').status_code==200
    assert once(inbox,tmp_path)
    assert c.get('/v1/lab/receipt',headers=auth(token)).json()['state']=='invalid'
    cleanup(inbox,int(time.time())+8*86400)
    assert not list(inbox.home.rglob('data.zip'))
    with inbox.db() as db:
        assert db.execute('SELECT count(*) FROM arrivals').fetchone()[0]==0
    assert c.get('/v1/lab/receipt',headers=auth(token)).status_code==403


def test_recheck_when_reference_arrives(lab,tmp_path):
    c,inbox=lab
    token=enroll(c).json()['ticket']
    send(c,token,0,b'data',b'data')
    (tmp_path/'lab_eval.py').write_text(f"""import json
from pathlib import Path
print(json.dumps({{'study':{STUDY!r},'state':'complete' if (Path(__file__).parent/'reference/600/result.json').exists() else 'awaiting_reference'}}))
""")
    assert once(inbox,tmp_path)
    assert not once(inbox,tmp_path)
    assert c.get('/v1/lab/receipt',headers=auth(token)).json()['state']=='awaiting_reference'
    ref=tmp_path/'reference/600'
    ref.mkdir(parents=True)
    (ref/'result.json').touch()
    assert once(inbox,tmp_path,now=int(time.time())+60)
    assert c.get('/v1/lab/receipt',headers=auth(token)).json()['state']=='complete'
