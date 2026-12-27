"""Blind, opt-in recomputation for the long pilot. Calls run under Journal.write()."""
import os
import secrets

from fastapi import HTTPException

from seneca.coordinator.lab_async import PROBES
from seneca.coordinator.lab_intake import TRAINER_460, digest

PROTOCOL = 'blind-v1'
WAIT = 180
LEASE = 240
MAX_TIME = 3600
MAX_REVIEWS = 2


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
    if backend not in ('CUDA', 'ROCM') or profile not in PROBES or profile=='torch-production':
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


def assign(db, key, turn, identity, now):
    actor, backend, profile, memory = identity
    # Prefer different accelerators, then different DeltaNet implementations.
    # Do not expose a producer's profile, ticket, digest or unverified delta.
    row = db.execute("""SELECT t.id,t.base FROM turns t JOIN peer_blocks p USING(id)
        WHERE t.state='queued' AND t.id>0 AND t.attempts=0 AND p.deadline>?
        AND t.client!=? AND p.actor!=? AND (p.backend!=? OR p.profile!=? OR p.memory!=?)
        AND NOT EXISTS (SELECT 1 FROM peer_blocks WHERE source=t.id AND actor=?)
        ORDER BY p.backend=?,
                 substr(p.profile,1,instr(p.profile,'-')-1)=?, t.id LIMIT 1""",
        (now,key,actor,backend,profile,memory,actor,backend,profile.split('-')[0])).fetchone()
    if not row:
        return False
    number = min(0,db.execute('SELECT min(id) FROM turns').fetchone()[0])-1
    owner = 'peer:'+secrets.token_hex(16)
    db.execute("""UPDATE turns SET state='running',owner=?,until=? WHERE id=?""",
               (owner,now+LEASE,row['id']))
    db.execute("""INSERT INTO turns(id,client,turn,base,owner,profile)
                  VALUES(?,?,?,?,?,?)""", (number,key,turn,row['base'],owner,profile))
    register(db,number,identity,row['id'],now+MAX_TIME)
    return True


def expire(db, now):
    expired = db.execute("""SELECT t.id,p.source FROM turns t
        JOIN peer_blocks p USING(id) JOIN turns s ON s.id=p.source
        WHERE t.id<0 AND t.state IN ('uploading','comparing')
        AND (s.until<=? OR s.state!='running' OR s.owner IS NOT t.owner)""",(now,)).fetchall()
    for r in expired:
        db.execute("UPDATE turns SET state='failed',owner=NULL WHERE id=?",(r['id'],))
        db.execute('DELETE FROM parts WHERE id=?',(r['id'],))
        count = db.execute('SELECT count(*) FROM peer_blocks WHERE source=?',(r['source'],)).fetchone()[0]
        db.execute('UPDATE peer_blocks SET deadline=? WHERE id=?',
                   (now+WAIT if count<MAX_REVIEWS else 0,r['source']))


def renew(db, r, now):
    peer = db.execute('SELECT * FROM peer_blocks WHERE id=?',(r['id'],)).fetchone()
    if not peer or r['id']>=0 or r['state']!='uploading' or peer['deadline']<=now:
        raise HTTPException(409, 'Review expired')
    if not db.execute("""UPDATE turns SET until=? WHERE id=? AND owner=?
        AND state='running' AND until>?""",
        (min(now+LEASE,peer['deadline']),peer['source'],r['owner'],now)).rowcount:
        raise HTTPException(409, 'Review expired')


def close(db, reviewer, state, metrics=None):
    db.execute('UPDATE turns SET state=?,owner=NULL,metrics=? WHERE id=?',
               (state,metrics,reviewer))
    db.execute('DELETE FROM parts WHERE id=?',(reviewer,))
