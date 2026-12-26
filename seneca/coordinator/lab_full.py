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
import threading

from fastapi import APIRouter, HTTPException, Request, Response

from seneca.full_wire import SPEC, LONG, SNAP_BYTES, BASE, LIMIT, decode
from seneca.coordinator.lab_intake import digest
from seneca.coordinator.lab_async import PROBES
from seneca.coordinator.lab_replay import ATTEMPTS, LEASE
from seneca.coordinator.lab_compare import compare


class Journal:
    """Immutable prefix + ordered accepted deltas define a version. No model in server RAM."""
    def __init__(self, inbox, *, long=False, cohort=0):
        self.spec = LONG if long else SPEC
        self.long = long
        self.inbox = inbox
        # Never import automatically accepted versions from the earlier pilot.
        self.path = inbox.home / ('full-v3.sqlite3' if long else legacy_name(cohort))
        with self.write() as db:
            if long:
                db.execute("CREATE TABLE IF NOT EXISTS snapshots(version INTEGER PRIMARY KEY, sha TEXT NOT NULL)")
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
        if row and time.time() >= row[0] + self.spec['lifetime']:
            raise HTTPException(410, 'Pilot closed')

    @staticmethod
    def head(db):
        return db.execute('SELECT COALESCE(MAX(version),0) FROM turns').fetchone()[0]

    def available(self):
        with self.write() as db:
            self.check_open(db)
            return dict(spec=self.spec, version=self.head(db))

    def snapshot(self,db,base):
        if not self.long:
            return None
        version = base - base % LONG['interval']
        if not version:
            return None
        row = db.execute("SELECT sha FROM snapshots WHERE version=?", (version,)).fetchone()
        if not row:
            raise HTTPException(503, 'Preparing next verified snapshot')
        return dict(version=version, sha=row[0], size=SNAP_BYTES)

    def history(self,db,base):
        snap = self.snapshot(db,base)
        start = snap['version'] if snap else 0
        return [dict(version=x['version'], lag=x['version']-1-x['base'], sha=x['sha'], size=x['size'])
                for x in db.execute('SELECT * FROM turns WHERE version>? AND version<=? ORDER BY version',(start,base))]

    def receipt(self,key):
        with self.write() as db:
            expire(db,time.time())
            checks=[]
            for row in db.execute('SELECT * FROM turns WHERE client=? ORDER BY turn',(key,)):
                lag=row['version']-1-row['base'] if row['version'] else None
                checks.append(dict(turn=row['turn'],state=row['state'],accepted=row['version'],
                                   lag=lag,metrics=json.loads(row['metrics']) if row['metrics'] else None))
            return dict(epoch=self.epoch,checks=checks)

    def assign(self, key, turn):
        if not 0 <= turn < self.spec['turns']:
            raise HTTPException(400, 'Unknown turn')
        with self.write() as db:
            self.check_open(db)
            r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            version = self.head(db)
            if not r:
                if version >= self.spec['versions']:
                    raise HTTPException(410, 'Pilot complete')
                # The next assignment can use the current *verified* prefix as
                # soon as the previous upload completes, even during a replay.
                if turn and not db.execute("SELECT 1 FROM turns WHERE client=? AND turn=? AND state!='uploading'",
                                          (key,turn-1)).fetchone():
                    raise HTTPException(409, 'Finish previous turn first')
                if db.execute('SELECT count(*) FROM turns').fetchone()[0] >= self.spec.get('assignments',24):
                    raise HTTPException(429, 'No more pilot assignments')
                if shutil.disk_usage(self.path.parent).free < 4*1024**3:
                    raise HTTPException(503, 'Pilot storage low')
                if not db.execute('SELECT 1 FROM pilot').fetchone():
                    db.execute('INSERT INTO pilot VALUES(?)',(int(time.time()),))
                if self.long:
                    # Remain available while the worker is preparing a checkpoint.
                    saved = db.execute("SELECT COALESCE(MAX(version),0) FROM snapshots").fetchone()[0]
                    version = min(version, saved + LONG['interval'] - 1)
                db.execute('INSERT INTO turns(client,turn,base) VALUES(?,?,?)',(key,turn,version))
                r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            if r['state']=='uploading' and version >= self.spec['versions']:
                raise HTTPException(410, 'Pilot complete')
            history = self.history(db,r['base'])
            return dict(epoch=self.epoch, base=r['base'], block=r['id']-1, history=history,
                        **({'mirror': True} if self.long and (self.path.parent/'async-cdn').is_dir() else {}),
                        snapshot=self.snapshot(db,r['base']), offset=r['pos'],
                        accepted=r['version'], sha=r['sha'],state=r['state'],profile=r['profile'])

    def mirror(self, key, kind, version):
        """Only issue a link for a verified object in this participant's assigned prefix."""
        from seneca.coordinator.lab_mirror import lookup
        interval = LONG['interval']
        expected = 'packet' if version % interval else 'snapshot'
        if not self.long or not 0 < version < LONG['versions'] or kind != expected:
            raise HTTPException(400, 'Unknown object')
        with self.write() as db:
            self.check_open(db)
            end = version - version % interval + interval
            if not db.execute('SELECT 1 FROM turns WHERE client=? AND base>=? AND base<?',
                              (key, version, end)).fetchone():
                raise HTTPException(403, 'Outside assigned history')
            if kind == 'snapshot':
                row = db.execute('SELECT sha, ? AS size FROM snapshots WHERE version=?',
                                 (SNAP_BYTES, version)).fetchone()
            else:
                row = db.execute("SELECT sha,size FROM turns WHERE version=? AND state='accepted'",
                                 (version,)).fetchone()
        if row:
            return lookup(self.path.parent, row['sha'], row['size'])

    def get(self, key, version, pos):
        if not (1 <= version <= self.spec['versions'] and 0 <= pos < LIMIT and pos % self.spec['part'] == 0):
            raise HTTPException(400, 'Unknown part')
        with self.write() as db:
            self.check_open(db)
            upper = version-version%LONG['interval']+LONG['interval'] if self.long else SPEC['versions']
            if (self.long and version % LONG['interval']==0) or not db.execute(
                    'SELECT 1 FROM turns WHERE client=? AND base>=? AND base<?',(key,version,upper)).fetchone():
                raise HTTPException(403, 'Outside assigned history')
            row = db.execute('SELECT data FROM turns JOIN parts USING(id) WHERE version=? AND parts.pos=?',
                             (version,pos)).fetchone()
            if not row:
                raise HTTPException(404, 'Part unavailable')
            return row[0]

    def snap_path(self,version):
        return self.path.parent / f'async-{version}.bf16'

    def get_snapshot(self,key,version,pos):
        if (not self.long or not 1 <= version < LONG['versions'] or version % LONG['interval']
                or not 0 <= pos < SNAP_BYTES or pos % LONG['part']):
            raise HTTPException(400,'Bad snapshot range')
        with self.write() as db:
            self.check_open(db)
            allowed = db.execute('SELECT 1 FROM turns WHERE client=? AND base>=? AND base<?',
                                 (key,version,version+LONG['interval'])).fetchone()
            if not allowed or not db.execute('SELECT 1 FROM snapshots WHERE version=?',(version,)).fetchone():
                raise HTTPException(403,'Outside assigned history')
        with self.snap_path(version).open('rb') as f:
            f.seek(pos)
            return f.read(LONG['part'])

    def append(self, key, turn, pos, size, sha, data, profile):
        if (profile not in PROBES or profile=='torch-production' or pos%self.spec['part'] or
                not 0 <= turn < self.spec['turns'] or not BASE < size <= LIMIT or (size-BASE)%268 or not 0 <= pos < size or
                len(data) != min(size-pos,self.spec['part']) or not re.fullmatch('[a-f0-9]{64}',sha)):
            raise HTTPException(400, 'Bad part')
        with self.write() as db:
            self.check_open(db)
            r = db.execute('SELECT * FROM turns WHERE client=? AND turn=?',(key,turn)).fetchone()
            if not r or (r['sha'] and (sha,size,profile) != (r['sha'],r['size'],r['profile'])):
                raise HTTPException(409, 'Missing assignment or changed packet')
            if r['state']!='uploading':
                return dict(accepted=r['version'], offset=size,state=r['state'])
            head = self.head(db)
            if head >= self.spec['versions']:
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
                        attempt=r['attempts']+1,
                        snapshot=journal.snapshot(db,r['base']),steps=journal.spec['steps'],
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
                if head>=journal.spec['versions']:
                    state='closed'
                else:
                    state='accepted'
                    version=head+1
        db.execute("""UPDATE turns SET state=?,owner=NULL,version=?,metrics=?
                      WHERE id=?""",(state,version,json.dumps(metrics,allow_nan=False) if metrics else None,r['id']))
        if version==journal.spec['versions']:
            db.execute("UPDATE turns SET state='closed',owner=NULL WHERE state IN ('queued','running','uploading')")
        return True


def legacy_name(cohort):
    return f'full-v2-{cohort}.sqlite3' if cohort else 'full-v2.sqlite3'


LEGACY_BATCHES = 18


class Legacy:
    """Keep 4.52's exact wire limits and route old receipts to their original batch."""
    def __init__(self, inbox):
        self.inbox = inbox
        self.lock = threading.RLock()
        self.batches = [Journal(inbox)]
        self.owners = {}
        for n in range(1, LEGACY_BATCHES):
            if not (inbox.home / legacy_name(n)).exists():
                break
            self.batches.append(Journal(inbox,cohort=n))
        for batch in self.batches:
            with batch.write() as db:
                self.owners.update((r[0],batch) for r in db.execute('SELECT DISTINCT client FROM turns'))

    def current(self):
        with self.lock:
            batch = self.batches[-1]
            with batch.write() as db:
                started = db.execute('SELECT started FROM pilot').fetchone()
                if (batch.head(db)<SPEC['versions'] and
                        db.execute('SELECT count(*) FROM turns').fetchone()[0]<24 and
                        (not started or time.time()<started[0]+SPEC['lifetime'])):
                    return batch
            if len(self.batches)>=LEGACY_BATCHES:
                raise HTTPException(410,'Short study complete')
            batch = Journal(self.inbox,cohort=len(self.batches))
            self.batches.append(batch)
            return batch

    def assign(self,key,turn):
        with self.lock:
            batch = self.owners.get(key) or self.current()
            result = batch.assign(key,turn)
            self.owners[key] = batch
            return result

    def lookup(self,key):
        if key not in self.owners:
            raise HTTPException(409,'Missing assignment')
        return self.owners[key]


def routes(inbox, *, long=False, rolling=False):
    legacy = Legacy(inbox) if rolling else None
    journal = legacy.batches[0] if legacy else Journal(inbox,long=long)
    def lookup(key):
        return legacy.lookup(key) if legacy else journal
    api = APIRouter(prefix='/v1/lab/full-long' if long else '/v1/lab/full', include_in_schema=False)
    buffers = asyncio.Semaphore(3)

    @api.get('/study')
    def study():
        from fastapi.responses import JSONResponse
        info = (legacy.current() if legacy else journal).available()
        return JSONResponse(info,headers={'Cache-Control':'no-store'})

    @api.get('/receipt')
    def receipt(req: Request):
        from fastapi.responses import JSONResponse
        key=journal.authorize(req)
        return JSONResponse(lookup(key).receipt(key),headers={'Cache-Control':'private, no-store'})

    @api.post('/turn/{turn}')
    def assign(turn: int, req: Request):
        key = journal.authorize(req)
        if turn==0:
            with inbox.db() as db:
                db.execute("BEGIN IMMEDIATE")
                inbox.bind(db,key,'async',uploaded=False)
                return (legacy or journal).assign(key, turn)
        return (legacy or journal).assign(key, turn)

    def append(target,key,turn,pos,*args):
        if turn==pos==0:
            with inbox.db() as db:
                db.execute("BEGIN IMMEDIATE")
                inbox.bind(db,key,'async')
                return target.append(key,turn,pos,*args)
        return target.append(key,turn,pos,*args)

    @api.get('/packet/{version}/{pos}')
    def packet(version: int, pos: int, req: Request):
        key = journal.authorize(req)
        data = lookup(key).get(key, version, pos)
        return Response(data, media_type='application/octet-stream',
                        headers={'Cache-Control':'private, no-store'})

    if long:
        @api.get('/mirror/{kind}/{version}')
        def mirror(kind: str, version: int, req: Request):
            from fastapi.responses import JSONResponse
            url = journal.mirror(journal.authorize(req), kind, version)
            return JSONResponse({'url': url}, headers={'Cache-Control': 'private, no-store'})

        @api.get('/snapshot/{version}/{pos}')
        def snapshot(version: int, pos: int, req: Request):
            data = journal.get_snapshot(journal.authorize(req),version,pos)
            return Response(data,media_type='application/octet-stream',
                            headers={'Cache-Control':'private, no-store'})

    @api.put('/turn/{turn}/{pos}')
    async def put(turn: int, pos: int, req: Request):
        key = await asyncio.to_thread(journal.authorize,req)
        target = lookup(key)
        if req.headers.get('x-pilot-epoch') != target.epoch:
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
            return await asyncio.to_thread(append,target,key,turn,pos,size,
                                           req.headers.get('x-packet-sha256',''),bytes(data),
                                           req.headers.get('x-seneca-profile',''))
    return api
