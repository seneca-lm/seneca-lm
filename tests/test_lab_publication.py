import hashlib
import json
import time

import pytest

from seneca.coordinator.lab_intake import Inbox, STUDY, digest
from seneca.coordinator.lab_publish import public_result, publish_ready
from seneca.coordinator.lab_worker import cleanup
from seneca.coordinator import lab_async


def report():
    return dict(study=STUDY, state='complete', verdict='both_pass',
                hardware=dict(gpu='RTX3090', backend='CUDA', platform='Linux',
                              kernel='fla', torch='private'),
                beta4={'trials':'private'}, enrolled_at=1,
                cases=[dict(steps=n, passed=True, serial=False, checkpointed=28,
                            payload='private', execution=dict(protocol=2,chunk=256),
                            participant=dict(compiled=True, tok_s=2024.6, reserved_gib=10.513,
                                             ce=4.147482, extra='private'),
                            cosine=.847791, ratio=1.0014252) for n in (24,600)])


def entry(store, consent='summary-v1'):
    key = digest(store.issue())
    sha = hashlib.sha256(key.encode()).hexdigest()
    store.append(key,64,sha,0,key.encode(),consent)
    record = dict(report(), receipt=sha[:12])
    (store.path(key)/'report.json').write_text(json.dumps(record))
    with store.db() as db:
        db.execute("UPDATE jobs SET state='complete' WHERE id=?",(key,))
    return key


def snapshot(tmp_path):
    dest=tmp_path/'community.json'
    dest.write_text(json.dumps(dict(model='Crowd-v1.7',precision='BF16',
                                    reference='Radeon AI PRO R9700',results=[{'gpu':'manual'}])))
    return dest


def test_no_backfill_no_failed_checks_no_identifiers(tmp_path):
    store=Inbox(tmp_path/'inbox')
    lab_async.init(store)
    dst=snapshot(tmp_path)
    original=dst.read_bytes()
    for opt in (None, '', 'summary', 'summary-v2', 'yes'):
        entry(store,opt)
    denied=entry(store)
    path=store.path(denied)/'report.json'
    item=json.loads(path.read_text())
    item['cases'][1]['passed']=False
    path.write_text(json.dumps(item))
    publish_ready(store,dst)
    assert dst.read_bytes()==original
    key=entry(store)
    publish_ready(store,dst)
    entry(store)
    publish_ready(store,dst)
    public=json.loads(dst.read_bytes())
    assert len(public['results'])==2 and public['results'][0]=={'gpu':'manual'}
    new=public['results'][1]
    assert new==public_result(report()) and new['gpu']=='RTX 3090'
    assert new['cases'][0]==dict(steps=600,tok_s=2025,reserved_gib=10.51,
                                 next_token_ce=4.1475,cosine=.847791,norm_ratio=1.00143,passed=True)
    for field in (key, 'payload','private','receipt','enrolled_at','beta4','sha','origin'):
        assert field not in dst.read_text()
    cleanup(store,time.time()+30*86400)
    with store.db() as db:
        assert not db.execute("SELECT * FROM lab_publication").fetchall()
    assert public==json.loads(dst.read_bytes())


def test_must_match_complete_upload_and_retry(tmp_path,monkeypatch):
    store=Inbox(tmp_path/'inbox')
    key=entry(store)
    dest=snapshot(tmp_path)
    original=dest.read_bytes()
    with store.db() as db:
        db.execute("UPDATE jobs SET state='checking'")
    publish_ready(store,dest)
    assert dest.read_bytes()==original
    with store.db() as db:
        db.execute("UPDATE jobs SET state='complete',sha='another'")
    publish_ready(store,dest)
    assert dest.read_bytes()==original
    with store.db() as db:
        db.execute("UPDATE jobs SET sha=?",(hashlib.sha256(key.encode()).hexdigest(),))
    with monkeypatch.context() as m:
        def fail(*a):
            raise OSError
        m.setattr('seneca.coordinator.lab_publish.os.replace',fail)
        with pytest.raises(OSError):
            publish_ready(store,dest)
        assert dest.read_bytes()==original
    publish_ready(store,dest)
    assert len(json.loads(dest.read_bytes())['results'])==2


@pytest.mark.parametrize('bad', [
    lambda r:r.update(verdict='investigate'),
    lambda r:r.update(study='different'),
    lambda r:r.update(diagnostic={}),
    lambda r:r['cases'].pop(),
    lambda r:r['cases'][0].update(steps=600),
    lambda r:r['cases'][0].update(cosine=.49),
    lambda r:r['cases'][1].update(ratio=4.1),
    lambda r:r['cases'][0]['participant'].update(tok_s=float('nan')),
    lambda r:r['cases'][0]['participant'].update(compiled=1),
    lambda r:r['hardware'].update(gpu='=custom'),
    lambda r:r['hardware'].update(platform='personal name'),
])
def test_withhold(bad):
    result=report()
    bad(result)
    with pytest.raises(ValueError):
        public_result(result)
