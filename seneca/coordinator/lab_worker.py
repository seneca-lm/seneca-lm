"""Private CPU queue for SENECA. No connection to the training scheduler."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from seneca.coordinator.lab_intake import Inbox, STUDY
from seneca.coordinator import lab_async


def cleanup(store,now):
    with store.db() as db:
        events=db.execute("SELECT id,state FROM jobs WHERE expires<=? AND state!='checking'",(now,)).fetchall()
        for event in events:
            path=store.path(event['id'])
            # Remove only this service's temporary uploads. Keep the private numeric analysis.
            (path/'data.zip').unlink(missing_ok=True)
            if path.exists() and not (path/'report.json').exists():
                try:
                    path.rmdir()
                except OSError:
                    pass
            db.execute("DELETE FROM arrivals WHERE id=?",(event['id'],))
            db.execute("DELETE FROM lab_publication WHERE id=?",(event['id'],))
            db.execute("DELETE FROM jobs WHERE id=?",(event['id'],))
        if events:
            lab_async.clean(db)


def once(store,base,now=None):
    now=int(time.time()) if now is None else now
    ready=(base/'reference/600/result.json').is_file()
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("UPDATE jobs SET state='queued' WHERE state='checking' AND changed<?",(now-720,))
        row=db.execute("""SELECT * FROM jobs WHERE expires>? AND
            (state='queued' OR (state='awaiting_reference' AND ? AND changed<?))
            ORDER BY changed LIMIT 1""",(now,ready,now-30)).fetchone()
        if row is None:
            return False
        key=row['id']
        arrival=db.execute("SELECT first_part,last_part FROM arrivals WHERE id=?",(key,)).fetchone()
        db.execute("UPDATE jobs SET state='checking', changed=?, tries=tries+1 WHERE id=?",(now,key))
    folder=store.path(key)
    archive=folder/'data.zip'
    state='invalid'
    try:
        if archive.stat().st_size!=row['total']:
            raise ValueError('size')
        with archive.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha']:
                raise ValueError('checksum')
        proc=subprocess.run([sys.executable,'-I','-B',str(base/'lab_eval.py'),str(archive)],
                            env={'PATH':'/usr/bin:/bin','HOME':str(base),'LANG':'C.UTF-8',
                                 'OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','HIP_VISIBLE_DEVICES':''},
                            timeout=480,capture_output=True,check=True)
        result=json.loads(proc.stdout)
        if result['study']!=STUDY or result['state'] not in ('complete','awaiting_reference'):
            raise ValueError('study')
        result.update(enrolled_at=row['created'], received_at=int(arrival['last_part']) if arrival else row['changed'],
                      first_part_at=arrival['first_part'] if arrival else None, checked_at=int(time.time()),
                      upload_span_s=round(arrival['last_part']-arrival['first_part'],3) if arrival else None,
                      receipt=row['sha'][:12], return_bytes=row['total'])
        with store.db() as db:
            profile=lab_async.report(db,key)
        if profile:
            result['beta4']=profile
        temp=folder/'report.tmp'
        temp.write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf-8')
        temp.replace(folder/'report.json')
        state=result['state']
    except (OSError,subprocess.TimeoutExpired):
        state='queued' if row['tries']<2 else 'invalid'
    except (ValueError,KeyError,subprocess.CalledProcessError):
        state='invalid'
    with store.db() as db:
        db.execute("UPDATE jobs SET state=?,changed=? WHERE id=?",(state,int(time.time()),key))
    print('Evaluation',row['sha'][:12],state,flush=True)
    return True


def run():
    os.umask(0o077)
    store=Inbox(os.environ['SENECA_LAB_INBOX'])
    base=Path(os.environ['SENECA_LAB_EVAL']).resolve()
    if not (base/'lab_eval.py').is_file():
        raise RuntimeError('No pinned evaluator.')
    lab_async.init(store)
    target=os.environ.get('SENECA_LAB_PUBLIC_RESULTS')
    while True:
        if target:
            from seneca.coordinator.lab_publish import publish_ready
            try:
                publish_ready(store, Path(target))
            except Exception as exc:
                # A read-only filesystem or bad public snapshot must not block checking.
                print('Publication deferred:',type(exc).__name__,flush=True)
        cleanup(store,int(time.time()))
        if not once(store,base):
            time.sleep(12)


if __name__=='__main__':
    run()
