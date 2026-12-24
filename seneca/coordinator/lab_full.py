"""Opt-in, single-host asynchronous pilot. Separate from both reference and production state."""
import asyncio
from contextlib import contextmanager
import hashlib
import re
import secrets
import shutil
import sqlite3
import tempfile
import time

from fastapi import APIRouter, HTTPException, Request, Response

from seneca.full_wire import SPEC, BASE, LIMIT, decode, weight
from seneca.coordinator.lab_intake import digest


class Journal:
    """Immutable prefix + ordered accepted deltas define a version. No model in server RAM."""
    def __init__(self, inbox):
        self.inbox = inbox
        self.path = inbox.home / 'full-v1.sqlite3'
        with self.write() as db:
            db.execute("CREATE TABLE IF NOT EXISTS pilot(started INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS epoch(id INTEGER PRIMARY KEY, token TEXT)")
            db.execute("INSERT OR IGNORE INTO epoch VALUES(1,?)", (secrets.token_hex(16),))
            self.epoch = db.execute("SELECT token FROM epoch WHERE id=1").fetchone()[0]
            db.execute("""CREATE TABLE IF NOT EXISTS turns(
                id INTEGER PRIMARY KEY, client TEXT, turn INTEGER, base INTEGER,
                version INTEGER UNIQUE, sha TEXT, size INTEGER, pos INTEGER DEFAULT 0,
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
                if turn and not db.execute('SELECT version FROM turns WHERE client=? AND turn=? AND version IS NOT NULL',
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
            if r['version'] is None and version >= SPEC['versions']:
                raise HTTPException(410, 'Pilot complete')
            history = [dict(version=x['version'], lag=x['version']-1-x['base'], sha=x['sha'], size=x['size'])
                       for x in db.execute('SELECT * FROM turns WHERE version<=? ORDER BY version',(r['base'],))]
            return dict(epoch=self.epoch, base=r['base'], block=r['id']-1, history=history, offset=r['pos'],
                        accepted=r['version'], sha=r['sha'])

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

    def append(self, key, turn, pos, size, sha, data):
        if (not 0 <= turn < SPEC['turns'] or not BASE < size <= LIMIT or (size-BASE)%268 or not 0 <= pos < size or
                len(data) != min(size-pos,SPEC['part']) or not re.fullmatch('[a-f0-9]{64}',sha)):
            raise HTTPException(400, 'Bad part')
        with self.write() as db:
            self.check_open(db)
            r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            if not r or (r['sha'] and (sha,size) != (r['sha'],r['size'])):
                raise HTTPException(409, 'Missing assignment or changed packet')
            if r['version']:
                return dict(accepted=r['version'], offset=size)
            head = self.head(db)
            if head >= SPEC['versions']:
                raise HTTPException(410, 'Pilot complete')
            if pos != r['pos']:
                raise HTTPException(409, 'Resume at the saved offset')
            db.execute('INSERT INTO parts VALUES(?,?,?)',(r['id'],pos,data))
            end = pos+len(data)
            version = None
            if end == size:
                h = hashlib.sha256()
                with tempfile.TemporaryFile(dir=self.path.parent) as f:
                    for part, in db.execute('SELECT data FROM parts WHERE id=? ORDER BY pos',(r['id'],)):
                        f.write(part)
                        h.update(part)
                    if h.hexdigest() != sha or f.tell() != size:
                        raise HTTPException(422, 'Invalid packet digest')
                    if db.execute('SELECT 1 FROM turns WHERE sha=? AND version IS NOT NULL',(sha,)).fetchone():
                        raise HTTPException(409, 'Already applied')
                    try:
                        decode(f)
                    except ValueError:
                        raise HTTPException(422, 'Invalid numeric packet') from None
                version = head+1
            db.execute('UPDATE turns SET version=?,sha=?,size=?,pos=? WHERE id=?',
                       (version,sha,size,end,r['id']))
            answer = dict(offset=end, accepted=version)
            if version:
                answer['weight'] = weight(head-r['base'])
            return answer


def routes(inbox):
    journal = Journal(inbox)
    api = APIRouter(prefix='/v1/lab/full', include_in_schema=False)
    buffers = asyncio.Semaphore(3)

    @api.get('/study')
    def study():
        return journal.available()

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
                                           req.headers.get('x-packet-sha256',''),bytes(data))
    return api
