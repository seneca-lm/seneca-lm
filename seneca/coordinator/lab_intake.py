"""Opt-in transfer of offline benchmark packets. Never issues community leases."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import time
from contextlib import closing, contextmanager

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

STUDY = "seneca-v17-fla-exact-24-600-v1"
# The launcher verifies this task against its pinned workload before any GPU work.
ASSIGNMENT = dict(model='1513f2fcbd5cfaee6c06dc316d16e739dfc2e1e9',
                  client='9cea61090176e93e5b2a607641066f00fa8f1bdc',
                  dataset='5703d58ed8a8209c459d041402de00a10e3e66d4',
                  windows='63bcc32d35d0dd77ac3cfd26bed0e345db831e7ccdb20a2fb92b80890a2c093f',
                  steps=[24,600], seed=30, context=4096, batch=2, accumulation=8,
                  precision='bf16', optimizer='adamw8bit', lr=0.0001, warmup=10, density=0.0625, protocol=2)
TRAINER_455 = 'eed9b81f6b3ca66ec1d5864fc4dea9c314aa2677'
ASSIGNMENT_455 = dict(ASSIGNMENT,client=TRAINER_455)
TRAINER_460 = '766af407fb2bf58d8ceaea8960bd919c252386a7'
ASSIGNMENT_460 = dict(ASSIGNMENT,client=TRAINER_460)
TRAINERS = {item['client']:item for item in (ASSIGNMENT,ASSIGNMENT_455,ASSIGNMENT_460)}
PART = 4 * 1024**2
LIMIT = 245_000_000
LIFETIME = 7 * 86400
DAY = 86400
DAILY = {'benchmark': 2, 'async': 20}
EMPTY_HOLD = 3600
# A slow GPU can spend 90 minutes tuning before downloading its first block.
WORK_HOLD = 4 * 3600
NAMES = ("waiting", "uploading", "queued", "checking", "awaiting_reference", "complete", "invalid")


def digest(s):
    return hashlib.sha256(s.encode("ascii")).hexdigest()


class Inbox:
    def __init__(self, path, *, public=False, slots=24):
        self.home = Path(path).resolve()
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.public = public
        self.slots = slots
        with self.db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, created INTEGER, expires INTEGER, origin TEXT,
                state TEXT, total INTEGER DEFAULT 0, sha TEXT DEFAULT '',
                pos INTEGER DEFAULT 0, changed INTEGER, tries INTEGER DEFAULT 0
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS arrivals (
                id TEXT PRIMARY KEY, first_part REAL, last_part REAL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS lab_publication (
                id TEXT PRIMARY KEY, sha TEXT NOT NULL, policy TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending'
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS lab_admissions (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, hold_until INTEGER
            )""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS lab_admissions_cleanup
                AFTER DELETE ON jobs BEGIN DELETE FROM lab_admissions WHERE id=OLD.id; END""")
            if public or db.execute("""SELECT 1 FROM jobs LEFT JOIN lab_admissions USING(id)
                                       WHERE origin!='invite' AND kind IS NULL LIMIT 1""").fetchone():
                self._restore_admissions(db)

    def _restore_admissions(self, db):
        """Recover pre-4.10 tickets. Async bytes are stored outside the inbox."""
        db.execute("BEGIN IMMEDIATE")
        db.execute("""INSERT OR IGNORE INTO lab_admissions
            SELECT id, CASE WHEN pos>0 THEN 'benchmark' ELSE 'legacy' END,
                   CASE WHEN pos=0 AND state='waiting' THEN created+? END
            FROM jobs WHERE origin!='invite'""", (WORK_HOLD,))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='b4_trials'").fetchone():
            db.execute("""UPDATE lab_admissions SET kind='benchmark',hold_until=NULL
                          WHERE id IN (SELECT id FROM b4_trials)""")
        for path in self.home.glob('full-v*.sqlite3'):
            if not re.fullmatch(r'full-v(?:2(?:-\d+)?|3)\.sqlite3', path.name):
                continue
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)) as journal:
                for key, uploaded in journal.execute("SELECT client,max(pos) FROM turns GROUP BY client"):
                    db.execute("""UPDATE lab_admissions SET kind='async',
                                  hold_until=CASE WHEN ?>0 THEN NULL ELSE hold_until END
                                  WHERE id=? AND kind!='benchmark'""", (uploaded,key))

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.home / 'jobs.sqlite3', timeout=4)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def path(self, key):
        if not re.fullmatch('[a-f0-9]{64}', key):
            raise ValueError('bad id')
        return self.home / key

    @staticmethod
    def _limit(kind, seconds):
        raise HTTPException(429, 'All test slots are reserved.' if kind=='slots' else
                            'Daily enrollment limit reached.', headers={
                            'Retry-After':str(max(1, seconds)), 'X-Seneca-Limit':kind,
                            'Cache-Control':'private, no-store'})

    def _daily_release(self, db, origin, kind, now, exclude=''):
        # Older clients omit the mode. Reserve a benchmark place until the
        # first Async assignment, then move it under the same write lock.
        bucket = 'benchmark' if kind=='legacy' else kind
        row = db.execute("""SELECT min(j.created+?,coalesce(a.hold_until,j.expires),j.expires) AS release
            FROM jobs j JOIN lab_admissions a USING(id)
            WHERE origin=? AND j.created>? AND j.expires>? AND j.id!=?
            AND coalesce(a.hold_until,j.expires)>?
            AND (CASE WHEN a.kind='legacy' THEN 'benchmark' ELSE a.kind END)=?
            ORDER BY release DESC LIMIT 1 OFFSET ?""",
            (DAY,origin,now-DAY,now,exclude,now,bucket,DAILY[bucket]-1)).fetchone()
        return bucket, row[0] if row else 0

    def issue(self, origin='invite', days=21, *, kind='legacy'):
        if kind not in ('legacy','async','benchmark'):
            raise HTTPException(400, 'Unknown study mode.')
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = int(time.time())
            if origin != 'invite':
                if not self.public:
                    raise HTTPException(403, 'An invitation is required.')
                # Only reclaim empty reservations. The normal worker removes
                # expired rows. Never shorten a partial upload or a receipt.
                db.execute("""UPDATE jobs SET expires=? WHERE expires>? AND origin!='invite'
                    AND state='waiting' AND pos=0 AND id IN
                    (SELECT id FROM lab_admissions WHERE hold_until<=?)""", (now,now,now))
                bucket, daily = self._daily_release(db, origin, kind, now)
                full = db.execute("""SELECT min(j.expires,coalesce(a.hold_until,j.expires)) AS release
                    FROM jobs j JOIN lab_admissions a USING(id)
                    WHERE j.expires>? AND j.origin!='invite'
                    ORDER BY release DESC LIMIT 1 OFFSET ?""",(now,self.slots-1)).fetchone()
                # If both limits bind, report the later possible opening.
                if full and full[0]>daily:
                    self._limit('slots', full[0]-now)
                if daily:
                    self._limit(bucket, daily-now)
            if shutil.disk_usage(self.home).free < (self.slots+2)*LIMIT + 3*1024**3:
                raise HTTPException(503, 'Intake paused.')
            secret = secrets.token_urlsafe(32)
            db.execute("INSERT INTO jobs(id,created,expires,origin,state,changed) VALUES(?,?,?,?,?,?)",
                       (digest(secret), now, now+days*86400, origin, 'waiting', now))
            if origin!='invite':
                hold = EMPTY_HOLD if kind=='async' else WORK_HOLD
                db.execute("INSERT INTO lab_admissions VALUES(?,?,?)",(digest(secret),kind,now+hold))
        return secret

    def bind(self, db, key, kind, *, uploaded=True):
        """Called inside the write transaction for first use or first bytes."""
        job = self.lookup(db,key)
        if job['origin']=='invite':
            return
        mode, hold = db.execute("SELECT kind,hold_until FROM lab_admissions WHERE id=?", (key,)).fetchone()
        if mode not in ('legacy',kind):
            raise HTTPException(403, 'Participation code belongs to another study mode.')
        if mode=='legacy' and kind=='async':
            now = int(time.time())
            bucket, daily = self._daily_release(db,job['origin'],kind,now,key)
            if daily:
                self._limit(bucket, daily-now)
        if uploaded:
            hold = None
        elif hold is not None:
            hold = job['created']+WORK_HOLD
        db.execute("UPDATE lab_admissions SET kind=?,hold_until=? WHERE id=?", (kind,hold,key))

    def lookup(self, db, key):
        entry = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
        if not entry or entry['expires'] <= time.time():
            raise HTTPException(403, 'Expired or invalid participation code.')
        return entry

    def status(self, key):
        with self.db() as db:
            r = self.lookup(db, key)
            status = dict(study=STUDY, state=r['state'], size=r['total'], sha256=r['sha'],
                          offset=r['pos'], chunk=PART, expires=r['expires'])
            consent = db.execute("SELECT policy FROM lab_publication WHERE id=? AND sha=?",
                                 (key,r['sha'])).fetchone()
            if consent:
                status['publication'] = consent['policy']
            return status

    def append(self, key, total, sha, offset, data, publication=None):
        if not 0 <= offset < total <= LIMIT or len(data) != min(PART, total-offset):
            raise HTTPException(400, 'Invalid chunk size.')
        if not re.fullmatch('[a-f0-9]{64}', sha):
            raise HTTPException(400, 'Invalid digest.')
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            r = self.lookup(db, key)
            if offset==0:
                self.bind(db,key,'benchmark')
            if r['state'] not in ('waiting', 'uploading') or offset != r['pos']:
                raise HTTPException(409, 'Refresh the saved offset.')
            if offset and (total != r['total'] or sha != r['sha']):
                raise HTTPException(409, 'This ticket is bound to another result.')
            if shutil.disk_usage(self.home).free < 3*1024**3:
                raise HTTPException(503, 'Intake paused.')
            dest = self.path(key)
            dest.mkdir(mode=0o700, exist_ok=True)
            with (dest/'data.zip').open('r+b' if offset else 'wb') as f:
                if f.seek(0, 2) < offset:
                    raise HTTPException(409, 'Incomplete storage.')
                f.seek(offset)
                f.write(data)
                f.truncate()
                f.flush()
                os.fsync(f.fileno())
            pos = offset + len(data)
            state = 'queued' if pos == total else 'uploading'
            now = time.time()
            db.execute("""INSERT INTO arrivals(id, first_part, last_part) VALUES(?,?,?)
                          ON CONFLICT(id) DO UPDATE SET last_part=excluded.last_part""", (key,now,now))
            db.execute("UPDATE jobs SET total=?,sha=?,pos=?,state=?,changed=? WHERE id=?",
                       (total, sha, pos, state, int(time.time()), key))
            # Only the final authenticated part can opt in, bound to this exact archive.
            if pos == total and publication == 'summary-v1':
                db.execute("INSERT INTO lab_publication(id,sha,policy) VALUES(?,?,?)",
                           (key,sha,publication))
        return self.status(key)


def routes(inbox: Inbox, salt: str):
    """The worker reads only committed files. No API for downloading submitted packets."""
    router = APIRouter(prefix='/v1/lab', include_in_schema=False)
    buffer_slots = asyncio.Semaphore(3)

    def answer(value):
        return JSONResponse(value, headers={'Cache-Control': 'private, no-store'})

    def auth(req):
        value = req.headers.get('authorization', '')
        if not re.fullmatch(r'Bearer [a-zA-Z0-9_-]{43}', value):
            raise HTTPException(403, 'Invalid participation code.')
        return digest(value[7:])

    @router.get('/study')
    def study(req: Request):
        # Older signed clients compare the complete assignment for equality.
        revision=req.headers.get('x-seneca-trainer',ASSIGNMENT['client'])
        if revision not in TRAINERS:
            raise HTTPException(400,'Unknown trainer.')
        assignment=TRAINERS[revision]
        return answer(dict(study=STUDY, access='open' if inbox.public else 'invite',
                           steps=assignment['steps'], assignment=assignment, beta4=lab_async.SPEC, returnLimit=LIMIT, chunk=PART))

    @router.post('/join')
    def join(req: Request):
        if req.headers.get('x-seneca-study') != STUDY:
            raise HTTPException(400, 'Unknown study.')
        host = req.client.host if req.client else 'unknown'
        if host in ('127.0.0.1', '::1'):
            host = req.headers.get('cf-connecting-ip', host)
        origin = hmac.new(salt.encode(), host.encode(), 'sha256').hexdigest()
        kind = req.headers.get('x-seneca-mode', 'legacy')
        return answer({'ticket': inbox.issue(origin, days=7, kind=kind), 'study': STUDY})

    @router.get('/receipt')
    def receipt(req: Request):
        from seneca.coordinator import lab_replay
        key = auth(req)
        status = inbox.status(key)
        with inbox.db() as db:
            status['replays'] = lab_replay.summary(db,key)
        return answer(status)

    @router.put('/part')
    async def part(req: Request):
        key = auth(req)
        state = await asyncio.to_thread(inbox.status,key)
        if state['state'] not in ('waiting','uploading'):
            raise HTTPException(409, 'Already submitted.')
        def integer(name):
            value = req.headers.get(name, '')
            if not re.fullmatch('[0-9]{1,10}', value):
                raise HTTPException(400, 'Missing size or offset.')
            return int(value)
        length = integer('content-length')
        offset = integer('x-part-offset')
        total = integer('x-result-size')
        if not 0 < length <= PART or total > LIMIT or req.headers.get('content-encoding'):
            raise HTTPException(413, 'Unexpected part size or encoding.')
        if offset != state['offset']:
            raise HTTPException(409, 'Refresh the saved offset.')
        if buffer_slots.locked():
            raise HTTPException(503, 'Transfer slots busy.')
        async with buffer_slots:
            async def read():
                buf = bytearray()
                async for block in req.stream():
                    if len(buf)+len(block) > length:
                        raise HTTPException(413, 'Oversize part.')
                    buf.extend(block)
                if len(buf)!=length:
                    raise HTTPException(400, 'Short part.')
                return buf
            try:
                payload = await asyncio.wait_for(read(), 120)
            except asyncio.TimeoutError:
                raise HTTPException(408, 'Transfer timed out.')
            choices = req.headers.getlist('x-seneca-publication')
            publication = choices[0] if len(choices) == 1 else None
            result = await asyncio.to_thread(inbox.append, key, total, req.headers.get('x-result-sha256',''), offset, payload, publication)
        return answer(result)
    from seneca.coordinator import lab_async, lab_install_compare
    lab_async.register(router,inbox,auth,buffer_slots)
    lab_install_compare.register(router,inbox,salt,answer)
    return router
