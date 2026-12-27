"""Blind, opt-in recomputation for the long pilot. Calls run under Journal.write()."""
import os
import secrets

from fastapi import HTTPException

from seneca.coordinator import lab_pace as pace
from seneca.coordinator.lab_async import PROBES
from seneca.coordinator.lab_intake import TRAINER_460, digest

PROTOCOL = 'blind-v1'
WAIT = 180
LEASE = 240
MAX_TIME = 3600
MAX_REVIEWS = 2
FP32 = ('torch-fp32','torch-mps','torch-cpu')


def valid_profile(profile):
    return profile in FP32 or (profile in PROBES and profile!='torch-production')


def compatible(backend,profile):
    if backend in ('MPS','CPU'):
        return profile == 'torch-'+backend.lower()
    return backend in ('CUDA','ROCM') and valid_profile(profile) and profile not in ('torch-cpu','torch-mps')


def mixed_enabled():
    # Allow operators to restrict pairings without interrupting existing leases.
    return os.getenv('SENECA_LAB_MIXED_PRECISION') == '1'


def enabled():
    return os.getenv('SENECA_LAB_PEER_CHECKS') == '1'


def setup(db):
    # Positive IDs are immutable training blocks. A negative turn can only
    # supply evidence for its source. It never uses a block or model version.
    db.execute("""CREATE TABLE IF NOT EXISTS peer_blocks(
        id INTEGER PRIMARY KEY, actor TEXT NOT NULL, backend TEXT NOT NULL,
        profile TEXT NOT NULL, memory TEXT NOT NULL, source INTEGER, deadline REAL DEFAULT 0,
        CHECK ((id>0 AND source IS NULL) OR (id<0 AND source>0)),
        UNIQUE(source, actor))""")


def reporting(db):
    """Private, live aggregates. Count only completed comparisons in the pass rate."""
    pace.setup(db)
    db.execute("""CREATE VIEW IF NOT EXISTS lab_peer_rates AS
        WITH outcomes AS (
            SELECT a.backend AS producer, a.profile AS producer_profile,
                   a.memory AS producer_memory,
                   CASE WHEN a.profile IN ('torch-cpu','torch-mps','torch-fp32') THEN 'fp32'
                        ELSE 'bf16' END AS producer_precision,
                   b.backend AS reviewer, b.profile AS reviewer_profile,
                   b.memory AS reviewer_memory,
                   CASE WHEN b.profile IN ('torch-cpu','torch-mps','torch-fp32') THEN 'fp32'
                        ELSE 'bf16' END AS reviewer_precision, t.state
            FROM peer_blocks b JOIN peer_blocks a ON a.id=b.source
            JOIN turns t ON t.id=b.id WHERE b.id<0)
        SELECT producer,producer_profile,producer_memory,producer_precision,
               reviewer,reviewer_profile,reviewer_memory,reviewer_precision,
               SUM(state='matched') AS matches,SUM(state='disputed') AS disputes,
               SUM(state='failed') AS incomplete,
               SUM(state IN ('uploading','comparing')) AS pending,
               ROUND(100.0*SUM(state='matched') /
                     NULLIF(SUM(state IN ('matched','disputed')),0),2) AS pass_percent
        FROM outcomes GROUP BY 1,2,3,4,5,6,7,8""")


def identify(journal, req, key):
    mode = req.headers.get('x-seneca-peer')
    if mode is None:
        return None
    if (not journal.long or not enabled() or mode != PROTOCOL
            or req.headers.get('x-seneca-trainer')!=TRAINER_460):
        raise HTTPException(409, 'Peer checks unavailable')
    backend = req.headers.get('x-seneca-backend')
    profile = req.headers.get('x-seneca-profile')
    memory = req.headers.get('x-seneca-memory')
    if memory not in ('small','medium','large'):
        raise HTTPException(400,'Unknown memory tier')
    if not compatible(backend,profile):
        raise HTTPException(400, 'Unknown peer profile')
    with journal.inbox.db() as db:
        origin = journal.inbox.lookup(db,key)['origin']
    # Use the existing salted admission bucket, scoped to this study.
    # Invites without an independent network bucket cannot be reviewers.
    if not origin or origin == 'invite':
        raise HTTPException(403, 'Public Async enrollment required')
    return digest(journal.epoch+origin), backend, profile, memory


def register(db, number, identity, source=None, deadline=0):
    db.execute('INSERT INTO peer_blocks VALUES(?,?,?,?,?,?,?)',
               (number, *identity, source, deadline))


def assign(db, key, turn, identity, now, speed=None, hint=None):
    actor, backend, profile, memory = identity
    # Prefer different accelerators, then different DeltaNet implementations.
    # Do not expose a producer's profile, ticket, digest or unverified delta.
    advanced = pace.enabled()
    rows = db.execute("""SELECT t.id,t.base,t.state,t.owner,p.backend,p.profile,
            a.seen,a.started,a.rate,a.prior,a.first_part,a.sealed
        FROM turns t JOIN peer_blocks p USING(id) LEFT JOIN peer_timing a USING(id)
        WHERE t.id>0 AND t.attempts=0 AND (
            (t.state='queued' AND p.deadline>?) OR
            (? AND (t.state='uploading' OR (t.state='running' AND t.owner LIKE 'peer:%'))))
        AND (SELECT count(*) FROM peer_blocks WHERE source=t.id) < ?
        AND t.client!=? AND p.actor!=? AND (p.backend!=? OR p.profile!=? OR p.memory!=?)
        AND NOT EXISTS (SELECT 1 FROM peer_blocks WHERE source=t.id AND actor=?)
        AND (? OR (p.profile IN (?,?,?))=?)
        ORDER BY p.backend=?,
                 substr(p.profile,1,instr(p.profile,'-')-1)=?, t.id""",
        (now,advanced,MAX_REVIEWS,key,actor,backend,profile,memory,actor,mixed_enabled(),*FP32,
         profile in FP32,backend,profile.split('-')[0]))
    row = pace.choose(db,rows,identity,speed,now,FP32) if advanced else rows.fetchone()
    if not row:
        return False
    if row['owner']:
        # Only replace an exceptionally slow computation with another ready
        # volunteer, in the same transaction. Never discard a sealed check.
        old = db.execute("SELECT id FROM turns WHERE id<0 AND owner=?",(row['owner'],)).fetchone()
        close(db,old['id'],'failed')
    number = min(0,db.execute('SELECT min(id) FROM turns').fetchone()[0])-1
    owner = 'peer:'+secrets.token_hex(16)
    db.execute("""UPDATE turns SET state=CASE WHEN state='uploading' THEN state ELSE 'running' END,
                  owner=?,until=? WHERE id=?""",
               (owner,now+LEASE,row['id']))
    db.execute("""INSERT INTO turns(id,client,turn,base,owner,profile)
                  VALUES(?,?,?,?,?,?)""", (number,key,turn,row['base'],owner,profile))
    # Heartbeats still expire after four minutes without progress from the client.
    # Allow slower clients time for setup and a full block, bounded by admission.
    maximum = 3*3600+1200 if profile in FP32 else MAX_TIME
    register(db,number,identity,row['id'],now+maximum)
    if advanced:
        pace.start(db,number,now,speed,hint)
    return True


def expire(db, now):
    if pace.enabled():
        for stalled in pace.stalled(db,now):
            db.execute("""UPDATE turns SET until=0 WHERE id>0 AND owner=(
                       SELECT owner FROM turns WHERE id=?)""",(stalled[0],))
    expired = db.execute("""SELECT t.id,p.source,t.owner FROM turns t
        JOIN peer_blocks p USING(id) JOIN turns s ON s.id=p.source
        WHERE t.id<0 AND t.state IN ('uploading','comparing')
        AND (s.until<=? OR s.state NOT IN ('running','uploading') OR s.owner IS NOT t.owner)""",(now,)).fetchall()
    for r in expired:
        close(db,r['id'],'failed')
        if not db.execute("""UPDATE turns SET owner=NULL,until=0,
                state=CASE WHEN state='running' THEN 'queued' ELSE state END
                WHERE id=? AND owner=? AND state IN ('running','uploading')""",
                (r['source'],r['owner'])).rowcount:
            continue
        count = db.execute('SELECT count(*) FROM peer_blocks WHERE source=?',(r['source'],)).fetchone()[0]
        db.execute('UPDATE peer_blocks SET deadline=? WHERE id=?',
                   (now+WAIT if count<MAX_REVIEWS else 0,r['source']))


def sealed(db, r, entry, now):
    """Reserve a sealed replay until its producer arrives. Only the last
    finisher schedules comparison, under the same writer lock as the seal."""
    if r['id'] < 0:
        source = db.execute('SELECT * FROM turns WHERE id=? AND owner=?',
                            (entry['source'],r['owner'])).fetchone()
        if source['state']=='uploading':
            # The reviewer can leave. Bound orphaned evidence independently
            # of its lease, allowing time for a slower FP32 source.
            profile = db.execute('SELECT profile FROM peer_blocks WHERE id=?',(source['id'],)).fetchone()[0]
            cap = 12000 if profile in FP32 else MAX_TIME
            db.execute('UPDATE turns SET until=? WHERE id=?',(now+cap,source['id']))
            return 'comparing',None
        reviewer = r
    else:
        if not r['owner']:
            if enabled():
                db.execute('UPDATE peer_blocks SET deadline=? WHERE id=?',(now+WAIT,r['id']))
            return 'queued',None
        source = r
        reviewer = db.execute("""SELECT * FROM turns WHERE id<0 AND owner=?
                               AND state='comparing'""",(r['owner'],)).fetchone()
        if not reviewer:
            return 'running',None
    db.execute('UPDATE turns SET until=? WHERE id=?',(now+LEASE,source['id']))
    return ('comparing' if r['id']<0 else 'running'),reviewer


def renew(db, r, now):
    peer = db.execute('SELECT * FROM peer_blocks WHERE id=?',(r['id'],)).fetchone()
    if not peer or r['id']>=0 or r['state']!='uploading' or peer['deadline']<=now:
        raise HTTPException(409, 'Review expired')
    if not db.execute("""UPDATE turns SET until=? WHERE id=? AND owner=?
        AND state IN ('running','uploading') AND until>?""",
        (min(now+LEASE,peer['deadline']),peer['source'],r['owner'],now)).rowcount:
        raise HTTPException(409, 'Review expired')


def close(db, reviewer, state, metrics=None):
    db.execute('UPDATE turns SET state=?,owner=NULL,metrics=? WHERE id=?',
               (state,metrics,reviewer))
    db.execute('DELETE FROM parts WHERE id=?',(reviewer,))
