"""Private post-acceptance audits. No public claim or result-writing endpoint."""
import hashlib
import json
import secrets
import time

LEASE = 120
ATTEMPTS = 3


def init(db):
    db.execute("""CREATE TABLE IF NOT EXISTS b4_replays (
        id TEXT, turn INTEGER, delta BLOB, state TEXT DEFAULT 'waiting',
        attempts INTEGER DEFAULT 0, owner TEXT, until REAL DEFAULT 0,
        cosine REAL, ratio REAL, PRIMARY KEY(id,turn))""")


def expire(db, now):
    db.execute("""UPDATE b4_replays SET state='failed',delta=NULL,owner=NULL
                  WHERE state='running' AND until<=? AND attempts>=?""", (now, ATTEMPTS))


def summary(db, key):
    rows = db.execute("""SELECT turn,state,cosine,ratio,until,attempts FROM b4_replays
                         WHERE id=? ORDER BY turn""", (key,))
    result = []
    for row in rows:
        state = row['state']
        if state=='running' and row['until']<=time.time():
            state = 'waiting' if row['attempts']<ATTEMPTS else 'failed'
        result.append(dict(turn=row['turn'],state=state,cosine=row['cosine'],ratio=row['ratio']))
    return result


def claim(store):
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        now = time.time()
        expire(db,now)
        row = db.execute("""SELECT a.id,a.turn,a.delta,r.block,r.digest,m.weights,t.record
                FROM b4_replays a JOIN jobs j USING(id)
                JOIN b4_rounds r USING(id,turn) JOIN b4_trials t USING(id)
                JOIN b4_models m ON m.version=r.base
                WHERE j.expires>? AND a.state IN ('waiting','running') AND a.until<=?
                  AND a.attempts<? ORDER BY a.attempts,r.finished LIMIT 1""",
                (now+LEASE,now,ATTEMPTS)).fetchone()
        if row is None:
            return None
        owner = secrets.token_hex(16)
        db.execute("""UPDATE b4_replays SET state='running',attempts=attempts+1,owner=?,until=?
                      WHERE id=? AND turn=?""", (owner,now+LEASE,row['id'],row['turn']))
        return dict(owner=owner,block=row['block'],base=row['weights'],delta=row['delta'],
                    digest=row['digest'],case=json.loads(row['record'])['selected'])


def renew(store, job):
    with store.db() as db:
        now = time.time()
        return db.execute("""UPDATE b4_replays SET until=? WHERE owner=? AND until>?
                AND id IN (SELECT id FROM jobs WHERE expires>?)""",
                (now+LEASE,job['owner'],now,now)).rowcount==1


def finish(store, job, replay=None):
    # Compare only the control delta, before any staleness weighting. No write
    # to b4_models. A lost lease cannot overwrite another worker's result.
    metrics = None
    if replay is not None:
        import numpy as np
        from seneca.coordinator.lab_async import SIZE
        if (len(replay)!=SIZE or len(job['delta'])!=SIZE or
                hashlib.sha256(job['delta']).hexdigest()!=job['digest']):
            raise ValueError('Unexpected replay data')
        a,b = (np.frombuffer(buf,'<f4').astype('float64') for buf in (job['delta'],replay))
        na,nb = (float(np.sqrt((v*v).sum())) for v in (a,b))
        if not (0<na<=.12 and 0<nb<=.12 and abs(b).max()<=.002):
            raise ValueError('Invalid replay norm')
        metrics = (max(-1.,min(1.,float((a*b).sum())/(na*nb))),nb/na)
    with store.db() as db:
        now = time.time()
        guard = """ WHERE owner=? AND state='running' AND until>?
                    AND id IN (SELECT id FROM jobs WHERE expires>?)"""
        args = (job['owner'],now,now)
        if metrics is not None:
            return db.execute("""UPDATE b4_replays SET state='checked',cosine=?,ratio=?,
                               delta=NULL,owner=NULL""" + guard, (*metrics,*args)).rowcount==1
        return db.execute("""UPDATE b4_replays SET owner=NULL,until=0,
              state=CASE WHEN attempts>=? THEN 'failed' ELSE 'waiting' END,
              delta=CASE WHEN attempts>=? THEN NULL ELSE delta END""" + guard,
              (ATTEMPTS,ATTEMPTS,*args)).rowcount==1
