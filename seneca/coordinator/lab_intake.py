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
from contextlib import contextmanager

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
PART = 4 * 1024**2
LIMIT = 245_000_000
LIFETIME = 7 * 86400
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

    def issue(self, origin='invite', days=21):
        now = int(time.time())
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if origin != 'invite':
                if not self.public:
                    raise HTTPException(403, 'An invitation is required.')
                count = db.execute("SELECT COUNT(*) FROM jobs WHERE origin=? AND created>?", (origin, now-86400)).fetchone()[0]
                if count >= 2:
                    raise HTTPException(429, 'Daily enrollment limit reached.')
            count = db.execute("SELECT COUNT(*) FROM jobs WHERE expires>? AND origin!='invite'", (now,)).fetchone()[0]
            if origin != 'invite' and count >= self.slots:
                raise HTTPException(429, 'All test slots are reserved.')
            if shutil.disk_usage(self.home).free < (self.slots+2)*LIMIT + 3*1024**3:
                raise HTTPException(503, 'Intake paused.')
            secret = secrets.token_urlsafe(32)
            db.execute("INSERT INTO jobs(id,created,expires,origin,state,changed) VALUES(?,?,?,?,?,?)",
                       (digest(secret), now, now+days*86400, origin, 'waiting', now))
        return secret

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
    def study():
        return answer(dict(study=STUDY, access='open' if inbox.public else 'invite',
                           steps=ASSIGNMENT['steps'], assignment=ASSIGNMENT, beta4=lab_async.SPEC, returnLimit=LIMIT, chunk=PART))

    @router.post('/join')
    def join(req: Request):
        if req.headers.get('x-seneca-study') != STUDY:
            raise HTTPException(400, 'Unknown study.')
        host = req.client.host if req.client else 'unknown'
        if host in ('127.0.0.1', '::1'):
            host = req.headers.get('cf-connecting-ip', host)
        origin = hmac.new(salt.encode(), host.encode(), 'sha256').hexdigest()
        return answer({'ticket': inbox.issue(origin, days=7), 'study': STUDY})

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
