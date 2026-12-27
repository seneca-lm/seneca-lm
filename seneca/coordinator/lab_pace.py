"""Private scheduling hints for opt-in blind checks. Never used to accept an update."""
import os
import statistics

from fastapi import HTTPException

from seneca.full_wire import LONG

PROTOCOL = 'v1'
TOKENS = LONG['steps'] * 8192
RELAX_AFTER = 45
FRESH = 240
STALL = 240
RESTART_COST = 45  # conservative allowance for fetching the prefix and setup


def enabled():
    return os.getenv('SENECA_LAB_SPEED_MATCHING') == '1'


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS peer_timing(
        id INTEGER PRIMARY KEY, started REAL NOT NULL, seen REAL NOT NULL,
        shared INTEGER NOT NULL, prior REAL, steps INTEGER DEFAULT 0,
        changed REAL, rate INTEGER, first_part REAL, sealed REAL, checked REAL)""")
    # Include pending sources in the denominator once their one-block budget
    # expires. No participant IDs, ticket hashes or raw speeds in the view.
    db.execute("""CREATE VIEW IF NOT EXISTS lab_peer_latency AS
        SELECT s.id AS block, t.state, s.sealed-s.started AS block_seconds,
            s.checked-s.sealed AS wait_seconds,
            EXISTS(SELECT 1 FROM peer_blocks p JOIN peer_timing r USING(id)
                   WHERE p.source=s.id AND r.started<s.sealed) AS parallel,
            CASE WHEN s.checked IS NOT NULL THEN s.checked-s.sealed<=s.sealed-s.started
                 WHEN unixepoch('now')-s.sealed>s.sealed-s.started THEN 0 END AS within_one_block
        FROM peer_timing s JOIN turns t USING(id)
        WHERE s.id>0 AND s.sealed IS NOT NULL""")


def headers(req):
    # The optional launcher extension is negotiated per assignment. Keep
    # existing desktop payloads and the short pilot protocol unchanged.
    if req.headers.get('x-seneca-pace') != PROTOCOL:
        return None
    def number(name, low, high):
        raw = req.headers.get(name)
        if raw is None:
            return None
        if not (1 <= len(raw) <= 6 and raw.isascii() and raw.isdecimal()
                and low <= int(raw) <= high):
            raise HTTPException(400, 'Invalid peer progress')
        return int(raw)
    return number('x-seneca-steps', 0, LONG['steps']), number('x-seneca-tps', 1, 200000)


def estimate(db, key, identity, hint):
    if hint and hint[1]:
        return hint[1]
    # Prefer the same ticket. For old clients infer *effective* throughput
    # from assignment to first PUT, with no transfer time for the packet.
    rows = db.execute("""SELECT t.client=? AS local, a.rate, a.first_part-a.started AS elapsed
        FROM peer_timing a JOIN peer_blocks p USING(id) JOIN turns t USING(id)
        WHERE p.actor=? AND p.backend=? AND p.profile=? AND p.memory=?
        AND a.sealed IS NOT NULL AND t.state NOT IN ('disputed','failed','rejected','closed')
        ORDER BY local DESC,a.sealed DESC LIMIT 3""", (key,*identity)).fetchall()
    rates = [r['rate'] or TOKENS/r['elapsed'] for r in rows
             if r['local']==rows[0]['local'] and (r['rate'] or r['elapsed']>=2)]
    return statistics.median(rates) if rates else None


def start(db, number, now, prior, hint):
    db.execute("""INSERT INTO peer_timing(id,started,seen,shared,prior) VALUES(?,?,?,?,?)""",
               (number, now, now, hint is not None, prior))


def progress(db, number, now, hint):
    if hint is None:
        return False
    steps, rate = hint
    if steps is None or steps < 8:
        rate = None
    # Repeated heartbeats indicate liveness but cannot fake forward progress
    # by resetting the stall timer. Ignore delayed/out-of-order samples.
    return db.execute("""UPDATE peer_timing SET seen=?,
        changed=CASE WHEN ?>steps THEN ? ELSE changed END,
        rate=CASE WHEN ?>=steps THEN COALESCE(?,rate) ELSE rate END,
        steps=max(steps,?) WHERE id=? AND shared=1""",
        (now,steps,now,steps,rate,steps or 0,number)).rowcount == 1


def part(db, number, now, final):
    db.execute("""UPDATE peer_timing SET first_part=COALESCE(first_part,?),seen=?,
                  sealed=CASE WHEN ? THEN ? ELSE sealed END WHERE id=?""",
               (now,now,final,now,number))


def stalled(db, now):
    # Only replace a stalled computation after it started. No timeouts
    # based on speed during compilation, packet encoding or transfers.
    return db.execute("""SELECT a.id FROM peer_timing a JOIN turns t USING(id)
        WHERE a.id<0 AND t.state='uploading' AND t.pos=0 AND a.shared=1
        AND a.steps BETWEEN 1 AND ? AND ?-a.changed>=
        CASE WHEN t.profile IN ('torch-cpu','torch-mps','torch-fp32') THEN 900 ELSE ? END""",
        (LONG['steps']-1,now,STALL)).fetchall()


def worthwhile(db, owner, speed, target):
    if not speed or not target:
        return False
    current = db.execute("""SELECT a.steps,a.rate FROM peer_timing a JOIN turns t USING(id)
        WHERE t.id<0 AND t.owner=? AND t.state='uploading' AND t.pos=0""",(owner,)).fetchone()
    if not current or not current['rate'] or not 8 <= current['steps'] < LONG['steps']:
        return False
    remaining = TOKENS*(1-current['steps']/LONG['steps'])/current['rate']
    return (current['rate'] < 0.6*target
            and TOKENS/speed + RESTART_COST < 0.8*remaining)


def choose(db, rows, identity, speed, now, fp32):
    _, backend, profile, _ = identity
    def rank(row):
        # Admission and hardware independence are checked by the common
        # SQL filter. Never speculate about the speed of a CPU vs a GPU.
        sealed = row['state'] != 'uploading'
        if not sealed and (not row['seen'] or now-row['seen'] >= FRESH):
            return None
        target = row['rate'] or row['prior']
        if not target and row['first_part'] and row['first_part']-row['started']>=2:
            target = TOKENS/(row['first_part']-row['started'])
        if speed and target:
            if speed < 0.8*target:
                return None
            tier = int(speed < target)
            if tier and (row['started'] is None or now-row['started'] < RELAX_AFTER):
                return None
        else:
            if (bool(speed) != bool(target) or (profile in fp32)!=(row['profile'] in fp32)
                    or (backend in ('CPU','MPS') or row['backend'] in ('CPU','MPS'))
                    and backend!=row['backend']):
                return None
            tier = 2  # cold start, both unknown within a comparable device class
        if row['owner'] and not worthwhile(db,row['owner'],speed,target):
            return None
        return (not sealed, tier, row['owner'] is not None, row['sealed'] or row['started'] or 0,
                row['backend']==backend, row['profile'].split('-')[0]==profile.split('-')[0],row['id'])
    ranked = [(score,row) for row in rows if (score:=rank(row)) is not None]
    return min(ranked,key=lambda pair:pair[0])[1] if ranked else None
