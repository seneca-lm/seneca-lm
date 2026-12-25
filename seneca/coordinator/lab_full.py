"""Opt-in, single-host asynchronous pilot. Separate from both reference and production state."""
import asyncio
from contextlib import contextmanager, closing
import hashlib
import io
import json
import re
import secrets
import shutil
import sqlite3
import tempfile
import time

from fastapi import APIRouter, HTTPException, Request, Response

from seneca.full_wire import SPEC, BASE, LIMIT, decode
from seneca.coordinator.lab_intake import digest
from seneca.coordinator.lab_async import PROBES
from seneca.coordinator.lab_replay import ATTEMPTS, LEASE
from seneca.coordinator.lab_compare import compare


class Journal:
    """Immutable prefix + ordered accepted deltas define a version. No model in server RAM."""
    def __init__(self, inbox):
        self.inbox = inbox
        # Never import automatically accepted versions from the earlier pilot.
        self.path = inbox.home / 'full-v2.sqlite3'
        with self.write() as db:
            db.execute("CREATE TABLE IF NOT EXISTS pilot(started INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS epoch(id INTEGER PRIMARY KEY, token TEXT)")
            db.execute("INSERT OR IGNORE INTO epoch VALUES(1,?)", (secrets.token_hex(16),))
            self.epoch = db.execute("SELECT token FROM epoch WHERE id=1").fetchone()[0]
            db.execute("""CREATE TABLE IF NOT EXISTS turns(
                id INTEGER PRIMARY KEY, client TEXT, turn INTEGER, base INTEGER,
                version INTEGER UNIQUE, sha TEXT, size INTEGER, pos INTEGER DEFAULT 0,
                state TEXT DEFAULT 'uploading', profile TEXT, owner TEXT,
                until REAL DEFAULT 0, attempts INTEGER DEFAULT 0, metrics TEXT,
                UNIQUE(client,turn))""")
            db.execute("""CREATE TABLE IF NOT EXISTS parts(
                id INTEGER, pos INTEGER, data BLOB, PRIMARY KEY(id,pos))""")

    @contextmanager
    def write(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def authorize(self, req):
        auth = req.headers.get('authorization','')
        if not re.fullmatch(r'Bearer [a-zA-Z0-9_-]{43}', auth):
            raise HTTPException(403, 'Participation code required')
        key = digest(auth[7:])
        self.inbox.status(key)
        return key

    def check_open(self, db):
        row = db.execute("SELECT started FROM pilot").fetchone()
        if row and time.time() >= row[0] + SPEC['lifetime']:
            raise HTTPException(410, 'Pilot closed')

    @staticmethod
    def head(db):
        return db.execute('SELECT COALESCE(MAX(version),0) FROM turns').fetchone()[0]

    def available(self):
        with self.write() as db:
            self.check_open(db)
            return dict(spec=SPEC, version=self.head(db))

    @staticmethod
    def history(db,base):
        return [dict(version=x['version'], lag=x['version']-1-x['base'], sha=x['sha'], size=x['size'])
                for x in db.execute('SELECT * FROM turns WHERE version<=? ORDER BY version',(base,))]

    def receipt(self,key):
        with self.write() as db:
            self.check_open(db)
            expire(db,time.time())
            checks=[]
            for row in db.execute('SELECT * FROM turns WHERE client=? ORDER BY turn',(key,)):
                lag=row['version']-1-row['base'] if row['version'] else None
                checks.append(dict(turn=row['turn'],state=row['state'],accepted=row['version'],
                                   lag=lag,metrics=json.loads(row['metrics']) if row['metrics'] else None))
            return dict(epoch=self.epoch,checks=checks)

    def assign(self, key, turn):
        if not 0 <= turn < SPEC['turns']:
            raise HTTPException(400, 'Unknown turn')
        with self.write() as db:
            self.check_open(db)
            r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            version = self.head(db)
            if not r:
                if version >= SPEC['versions']:
                    raise HTTPException(410, 'Pilot complete')
                # The next assignment can use the current *verified* prefix as
                # soon as the previous upload completes, even during a replay.
                if turn and not db.execute("SELECT 1 FROM turns WHERE client=? AND turn=? AND state!='uploading'",
                                          (key,turn-1)).fetchone():
                    raise HTTPException(409, 'Finish previous turn first')
                if db.execute('SELECT count(*) FROM turns').fetchone()[0] >= 24:
                    raise HTTPException(429, 'No more pilot assignments')
                if shutil.disk_usage(self.path.parent).free < 4*1024**3:
                    raise HTTPException(503, 'Pilot storage low')
                if not db.execute('SELECT 1 FROM pilot').fetchone():
                    db.execute('INSERT INTO pilot VALUES(?)',(int(time.time()),))
                db.execute('INSERT INTO turns(client,turn,base) VALUES(?,?,?)',(key,turn,version))
                r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            if r['state']=='uploading' and version >= SPEC['versions']:
                raise HTTPException(410, 'Pilot complete')
            history = self.history(db,r['base'])
            return dict(epoch=self.epoch, base=r['base'], block=r['id']-1, history=history, offset=r['pos'],
                        accepted=r['version'], sha=r['sha'],state=r['state'],profile=r['profile'])

    def get(self, key, version, pos):
        if not (1 <= version <= SPEC['versions'] and 0 <= pos < LIMIT and pos % SPEC['part'] == 0):
            raise HTTPException(400, 'Unknown part')
        with self.write() as db:
            self.check_open(db)
            if not db.execute('SELECT 1 FROM turns WHERE client=? AND base>=?',(key,version)).fetchone():
                raise HTTPException(403, 'Outside assigned history')
            row = db.execute('SELECT data FROM turns JOIN parts USING(id) WHERE version=? AND parts.pos=?',
                             (version,pos)).fetchone()
            if not row:
                raise HTTPException(404, 'Part unavailable')
            return row[0]

    def append(self, key, turn, pos, size, sha, data, profile):
        if (profile not in PROBES or profile=='torch-production' or pos%SPEC['part'] or
                not 0 <= turn < SPEC['turns'] or not BASE < size <= LIMIT or (size-BASE)%268 or not 0 <= pos < size or
                len(data) != min(size-pos,SPEC['part']) or not re.fullmatch('[a-f0-9]{64}',sha)):
            raise HTTPException(400, 'Bad part')
        with self.write() as db:
            self.check_open(db)
            r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            if not r or (r['sha'] and (sha,size,profile) != (r['sha'],r['size'],r['profile'])):
                raise HTTPException(409, 'Missing assignment or changed packet')
            if r['state']!='uploading':
                return dict(accepted=r['version'], offset=size,state=r['state'])
            head = self.head(db)
            if head >= SPEC['versions']:
                raise HTTPException(410, 'Pilot complete')
            if pos != r['pos']:
                raise HTTPException(409, 'Resume at the saved offset')
            db.execute('INSERT INTO parts VALUES(?,?,?)',(r['id'],pos,data))
            end = pos+len(data)
            state = 'uploading'
            if end == size:
                h = hashlib.sha256()
                with tempfile.TemporaryFile(dir=self.path.parent) as f:
                    for part, in db.execute('SELECT data FROM parts WHERE id=? ORDER BY pos',(r['id'],)):
                        f.write(part)
                        h.update(part)
                    if h.hexdigest() != sha or f.tell() != size:
                        raise HTTPException(422, 'Invalid packet digest')
                    if db.execute("SELECT 1 FROM turns WHERE sha=? AND state!='uploading'",(sha,)).fetchone():
                        raise HTTPException(409, 'Already submitted')
                    try:
                        decode(f)
                    except ValueError:
                        raise HTTPException(422, 'Invalid numeric packet') from None
                state = 'queued'
            db.execute('UPDATE turns SET state=?,sha=?,size=?,pos=?,profile=? WHERE id=?',
                       (state,sha,size,end,profile,r['id']))
            return dict(offset=end,accepted=None,state=state)

    def copy_packet(self, dest, column, value, sha, size):
        """Only for the trusted worker. Never expose unverified parts over HTTP."""
        query = {'version':'SELECT id FROM turns WHERE version=?',
                 'owner':"SELECT id FROM turns WHERE owner=? AND state='running'"}[column]
        h=hashlib.sha256()
        with closing(sqlite3.connect(self.path,timeout=15)) as db:
            row=db.execute(query,(value,)).fetchone()
            if not row:
                raise InterruptedError('Assignment no longer available')
            for data, in db.execute('SELECT data FROM parts WHERE id=? ORDER BY pos',row):
                dest.write(data)
                h.update(data)
        if dest.tell()!=size or h.hexdigest()!=sha:
            raise ValueError('Corrupt stored packet')


def expire(db,now):
    db.execute("""UPDATE turns SET state=CASE WHEN attempts>=? THEN 'failed' ELSE 'queued' END,
                  owner=NULL WHERE state='running' AND until<=?""",(ATTEMPTS,now))


def claim(journal):
    with journal.write() as db:
        journal.check_open(db)
        expire(db,time.time())
        for r in db.execute("SELECT * FROM turns WHERE state='queued' ORDER BY attempts,id").fetchall():
            try:
                journal.inbox.status(r['client'])
            except HTTPException:
                db.execute("UPDATE turns SET state='failed' WHERE id=?",(r['id'],))
                continue
            owner=secrets.token_hex(16)
            db.execute("""UPDATE turns SET state='running',owner=?,until=?,attempts=attempts+1
                          WHERE id=?""",(owner,time.time()+LEASE,r['id']))
            return dict(owner=owner,block=r['id']-1,case=r['profile'],base=r['base'],
                        history=journal.history(db,r['base']),sha=r['sha'],size=r['size'])


def renew(journal,job):
    with journal.write() as db:
        journal.check_open(db)
        now=time.time()
        return db.execute("""UPDATE turns SET until=? WHERE owner=? AND state='running'
                          AND until>?""",(now+LEASE,job['owner'],now)).rowcount==1


def finish(journal,job,replay=None):
    """Compare outside the writer transaction. Only the current lease can commit."""
    metrics=None
    if replay is not None:
        if not renew(journal,job):
            return False
        with tempfile.TemporaryFile(dir=journal.path.parent) as original:
            journal.copy_packet(original,'owner',job['owner'],job['sha'],job['size'])
            metrics=compare(original,io.BytesIO(replay))
    with journal.write() as db:
        journal.check_open(db)
        r=db.execute("SELECT * FROM turns WHERE state='running' AND owner=? AND until>?",
                     (job['owner'],time.time())).fetchone()
        if r is None:
            return False
        version=None
        if metrics is None:
            state='queued' if r['attempts']<ATTEMPTS else 'failed'
        elif not all(part['passed'] for part in metrics.values()):
            state='rejected'
        else:
            try:
                journal.inbox.status(r['client'])
            except HTTPException:
                state='failed'
            else:
                head=journal.head(db)
                if head>=SPEC['versions']:
                    state='closed'
                else:
                    state='accepted'
                    version=head+1
        db.execute("""UPDATE turns SET state=?,owner=NULL,version=?,metrics=?
                      WHERE id=?""",(state,version,json.dumps(metrics,allow_nan=False) if metrics else None,r['id']))
        if version==SPEC['versions']:
            db.execute("UPDATE turns SET state='closed',owner=NULL WHERE state IN ('queued','running','uploading')")
        return True


def routes(inbox):
    journal = Journal(inbox)
    api = APIRouter(prefix='/v1/lab/full', include_in_schema=False)
    buffers = asyncio.Semaphore(3)

    @api.get('/study')
    def study():
        return journal.available()

    @api.get('/receipt')
    def receipt(req: Request):
        from fastapi.responses import JSONResponse
        return JSONResponse(journal.receipt(journal.authorize(req)),headers={'Cache-Control':'private, no-store'})

    @api.post('/turn/{turn}')
    def assign(turn: int, req: Request):
        return journal.assign(journal.authorize(req), turn)

    @api.get('/packet/{version}/{pos}')
    def packet(version: int, pos: int, req: Request):
        data = journal.get(journal.authorize(req), version, pos)
        return Response(data, media_type='application/octet-stream',
                        headers={'Cache-Control':'private, no-store'})

    @api.put('/turn/{turn}/{pos}')
    async def put(turn: int, pos: int, req: Request):
        key = await asyncio.to_thread(journal.authorize,req)
        if req.headers.get('x-pilot-epoch') != journal.epoch:
            raise HTTPException(409, 'Pilot changed')
        try:
            length = int(req.headers.get('content-length',''))
            size = int(req.headers.get('x-packet-size',''))
        except ValueError:
            raise HTTPException(400, 'Missing size') from None
        if not 0 < length <= SPEC['part']:
            raise HTTPException(413, 'Invalid part length')
        async with buffers:
            data = bytearray()
            async for chunk in req.stream():
                if len(data)+len(chunk)>length:
                    raise HTTPException(413, 'Oversized part')
                data.extend(chunk)
            if len(data) != length:
                raise HTTPException(400, 'Short body')
            return await asyncio.to_thread(journal.append,key,turn,pos,size,
                                           req.headers.get('x-packet-sha256',''),bytes(data),
                                           req.headers.get('x-seneca-profile',''))
    return api
