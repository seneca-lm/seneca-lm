"""HTTP and database boundaries for public lab enrolment. No real tickets."""
from concurrent.futures import ThreadPoolExecutor
import inspect
import time

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from seneca.coordinator import lab_full, lab_intake as intake


@pytest.fixture
def api(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(intake.shutil,'disk_usage',lambda _: SimpleNamespace(free=100*1024**3))
    inbox = intake.Inbox(tmp_path, public=True, slots=96)
    options = dict(telemetry=dict(tracing=False, metrics=False, logs=False)) if (
        'telemetry' in inspect.signature(FastAPI.__init__).parameters) else {}
    app = FastAPI(**options)
    app.include_router(intake.routes(inbox, 'test'))
    app.include_router(lab_full.routes(inbox, long=True))
    clock = [int(time.time())]
    monkeypatch.setattr(time, 'time', lambda: clock[0])
    with TestClient(app) as c:
        yield c, inbox, clock


def join(c, kind=None):
    headers = {'X-Seneca-Study':intake.STUDY}
    if kind:
        headers['X-Seneca-Mode'] = kind
    return c.post('/v1/lab/join',headers=headers)


def token(c, kind=None):
    response = join(c,kind)
    assert response.status_code == 200
    return response.json()['ticket']


def auth(ticket):
    return {'Authorization':'Bearer '+ticket}


def turn(c,ticket):
    return c.post('/v1/lab/full-long/turn/0',headers=auth(ticket))


def test_two_computers_share_separate_quotas_and_rolling_window(api):
    c,inbox,clock = api
    assert join(c,'wrong').status_code==400
    first = token(c,'async')
    assert turn(c,first).status_code==200
    assert turn(c,first).status_code==200
    for _ in range(19):
        token(c,'async')
    for _ in range(2):
        token(c,'benchmark')
    clock[0] += 60
    for kind,hold in [('async',intake.EMPTY_HOLD),('benchmark',intake.WORK_HOLD)]:
        r = join(c,kind)
        assert r.status_code==429 and r.headers['X-Seneca-Limit']==kind
        assert int(r.headers['Retry-After'])==hold-60
    clock[0] += intake.EMPTY_HOLD-60
    token(c,'async')
    assert turn(c,first).status_code==200
    assert join(c,'benchmark').status_code==429
    assert inbox.issue('other-ip',kind='async')
    assert inbox.issue()


def test_first_upload_keeps_receipt_and_takes_full_24_hours(api):
    c,inbox,clock = api
    t = token(c,'benchmark')
    headers = {**auth(t),'X-Part-Offset':'0','X-Result-Size':str(intake.PART+1),
               'X-Result-Sha256':'a'*64}
    assert c.put('/v1/lab/part',headers=headers,content=b'a'*intake.PART).status_code==200
    clock[0] += 37
    u = token(c,'benchmark')
    headers.update(auth(u))
    assert c.put('/v1/lab/part',headers=headers,content=b'a'*intake.PART).status_code==200
    clock[0] += intake.DAY-38
    assert join(c,'benchmark').headers['Retry-After']=='1'
    clock[0] += 1
    token(c,'benchmark')
    assert join(c,'benchmark').headers['Retry-After']=='37'
    assert inbox.status(intake.digest(t))['offset']==intake.PART


def test_legacy_reclassification_no_mode_switch_or_overbooking(api):
    c,inbox,clock = api
    for _ in range(3):
        assert turn(c,token(c)).status_code==200
    a = token(c,'async')
    b = token(c,'benchmark')
    assert turn(c,b).status_code==403
    headers = {**auth(a),'X-Part-Offset':'0','X-Result-Size':'1','X-Result-Sha256':'a'*64}
    assert c.put('/v1/lab/part',headers=headers,content=b'a').status_code==403
    for _ in range(16):
        token(c,'async')
    denial = turn(c,token(c))
    assert denial.status_code==429 and denial.headers['X-Seneca-Limit']=='async'
    clock[0] += intake.WORK_HOLD
    token(c,'async')
    assert turn(c,a).status_code==403


def test_global_slots_and_recovery_of_pre_upgrade_uploads(api):
    c,inbox,clock = api
    inbox.slots = 3
    empty,partial,profile = [token(c,k) for k in ('async','async','benchmark')]
    assert turn(c,partial).status_code==200
    with lab_full.Journal(inbox,long=True).write() as db:
        db.execute('UPDATE turns SET pos=100')
    with inbox.db() as db:
        db.execute('INSERT INTO b4_trials VALUES(?,?,?)',(intake.digest(profile),clock[0],'{}'))
        db.execute('DELETE FROM lab_admissions')
    intake.Inbox(inbox.home,public=True,slots=3)
    r = join(c,'async')
    assert r.status_code==429 and r.headers['X-Seneca-Limit']=='slots'
    assert int(r.headers['Retry-After'])==intake.WORK_HOLD
    clock[0] += intake.WORK_HOLD
    token(c,'async')
    for t in (partial,profile):
        assert c.get('/v1/lab/receipt',headers=auth(t)).status_code==200
    assert c.get('/v1/lab/receipt',headers=auth(empty)).status_code==403
    assert join(c,'async').status_code==429


def test_concurrent_last_slot(api):
    c,inbox,clock = api
    def attempt(_):
        try:
            inbox.issue('network',kind='async')
            return 200
        except HTTPException as exc:
            return exc.status_code
    with ThreadPoolExecutor(max_workers=6) as pool:
        codes = list(pool.map(attempt,range(25)))
    assert sorted(codes)==[200]*20+[429]*5
