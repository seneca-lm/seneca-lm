"""Beta 4. Isolated online SPK3 control experiment, never a production model."""
import asyncio
import hashlib
import json
import math
import os
import re
import time

from fastapi import HTTPException, Request, Response

from seneca.coordinator import lab_replay

COUNT = 151441
SIZE = 4 * COUNT
SPEC = dict(version=4, probes=16, controls=COUNT, exchanges=3,
            steps_per_exchange=8, blocks=72, half_steps=32, profile='4.49-fixed-v1')
PROBES = {'torch-matched','fla-matched','torch-production','fla-tuned','torch-tuned','fla-lean','torch-lean'}
STATES = {'ok','unavailable','oom','failed','low_budget','time_limit','runtime_exit','dependency',
          'kernel_fallback','needs_adam8','grad_error','no_bf16','no_gpu','unexpected_gpu'}
PHASES = {'startup','model','compile','optimizer','forward_backward','exchange','encode'}


def require(ok, code=422):
    if not ok:
        raise HTTPException(code, 'Incompatible beta 4 record.')


def number(x, low, high):
    return type(x) in (float,int) and low <= x <= high and math.isfinite(x)


def validate_trials(obj):
    require(type(obj) is dict and set(obj)=={'gpu','os','trials','selected'})
    require(isinstance(obj['gpu'],str) and re.fullmatch(
        r'(?:RTX|RX|W|R|A|L)\d{2,4}(?:TI|XTX|XT|SUPER)?|NVIDIA|AMD',obj['gpu']))
    require(obj['os'] in ('Linux','Windows'))
    trials=obj['trials']
    require(type(trials) is dict and {'torch-production','torch-matched','fla-matched'}<=set(trials)<=PROBES)
    for k,r in trials.items():
        require(type(r) is dict and isinstance(r.get('status'),str) and r['status'] in STATES)
        require(isinstance(r.get('phase'),str) and r['phase'] in PHASES)
        keys={'status','phase','steps','budget_mib','peak_mib','capacity_mib','serial','ckpt','chunk','resident'}
        for name,cap in zip(('steps','budget_mib','peak_mib','capacity_mib','ckpt','chunk','resident'),
                            (16,1000000,1000000,1000000,28,8192,20)):
            require(type(r.get(name)) is int and 0<=r[name]<=cap)
        require(type(r.get('serial')) is bool)
        if r['status']=='ok':
            keys.update(('ce','seconds','tok_s','warmup_s','compile_s','compiled','head','loss_ckpt','attention','offload'))
            require(r['steps']==16 and r['budget_mib']>0 and r['peak_mib']>0)
            require(number(r.get('ce'),0,100) and number(r.get('tok_s'),1,1e7))
            require(all(number(r.get(i),0,1000) for i in ('seconds','warmup_s','compile_s')))
            require(all(type(r.get(i)) is bool for i in ('compiled','head','loss_ckpt','offload')))
            require(r.get('attention') in ('sdpa','sdpa_expanded','sdpa_host','sdpa_chunkbwd','chunked','flash_metal'))
        require(set(r)==keys)
    selected=obj['selected']
    require(selected is None or (isinstance(selected,str) and selected in trials and
            selected!='torch-production' and trials[selected]['status']=='ok'))


def parse(raw):
    try:
        return json.loads(raw)
    except (ValueError,RecursionError,OverflowError):
        raise HTTPException(422,'Invalid numeric report.') from None


def init(store):
    with store.db() as db:
        lab_replay.init(db)
        db.execute("""CREATE TABLE IF NOT EXISTS b4_models (
                   version INTEGER PRIMARY KEY, weights BLOB NOT NULL)""")
        db.execute("INSERT OR IGNORE INTO b4_models VALUES(0,zeroblob(?))",(SIZE,))
        db.execute('CREATE TABLE IF NOT EXISTS b4_cursor (singleton INTEGER PRIMARY KEY, seq INTEGER)')
        db.execute('INSERT OR IGNORE INTO b4_cursor VALUES(1,0)')
        db.execute("""CREATE TABLE IF NOT EXISTS b4_trials (
                   id TEXT PRIMARY KEY, stamp INTEGER, record TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS b4_rounds (
                   id TEXT, turn INTEGER, started REAL, base INTEGER, block INTEGER, applied INTEGER,
                   finished REAL, digest TEXT, norm REAL, metrics TEXT, PRIMARY KEY(id,turn))""")


def clean(db):
    # Retain only the current model and states still needed to resume a live ticket.
    db.execute("DELETE FROM b4_rounds WHERE id NOT IN (SELECT id FROM jobs)")
    db.execute("DELETE FROM b4_trials WHERE id NOT IN (SELECT id FROM jobs)")
    db.execute("DELETE FROM b4_replays WHERE id NOT IN (SELECT id FROM jobs)")
    db.execute("""DELETE FROM b4_models WHERE version < (SELECT max(version) FROM b4_models)
                  AND version NOT IN (SELECT base FROM b4_rounds UNION
                  SELECT applied FROM b4_rounds WHERE applied IS NOT NULL UNION
                  SELECT applied-1 FROM b4_rounds WHERE applied IS NOT NULL)""")


def snapshot(db,version):
    return db.execute('SELECT weights FROM b4_models WHERE version=?',(version,)).fetchone()[0]


def transact(store,key,op,turn,raw,replay=False):
    import numpy as np
    require(op in ('trials','base','delta','metrics') and 0<=turn<SPEC['exchanges'])
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        job=store.lookup(db,key)
        require(job['state']=='waiting',409)
        trial=db.execute('SELECT record FROM b4_trials WHERE id=?',(key,)).fetchone()
        if op=='trials':
            obj=parse(raw)
            validate_trials(obj)
            store.bind(db,key,'benchmark')
            record=json.dumps(obj,allow_nan=False,sort_keys=True)
            require(not trial or trial[0]==record,409)
            db.execute("INSERT OR IGNORE INTO b4_trials VALUES(?,?,?)",(key,int(time.time()),record))
            return b'',{}
        require(trial and json.loads(trial[0])['selected'],409)
        row=db.execute('SELECT * FROM b4_rounds WHERE id=? AND turn=?',(key,turn)).fetchone()
        current=db.execute('SELECT max(version) FROM b4_models').fetchone()[0]
        if op=='base':
            if row is None:
                if turn:
                    require(db.execute('SELECT 1 FROM b4_rounds WHERE id=? AND turn=? AND metrics IS NOT NULL',
                                       (key,turn-1)).fetchone(),409)
                # Assign all 72 disjoint eight-step blocks before cycling.
                block=db.execute('SELECT seq FROM b4_cursor').fetchone()[0] % SPEC['blocks']
                db.execute('UPDATE b4_cursor SET seq=seq+1')
                db.execute('INSERT INTO b4_rounds(id,turn,started,base,block) VALUES(?,?,?,?,?)',
                           (key,turn,time.time(),current,block))
            else:
                block=row['block']
            base=row['base'] if row else current
            return snapshot(db,base),{'X-Base':str(base),'X-Block':str(block)}
        require(row is not None,409)
        version=row['applied']
        if op=='metrics':
            require(version is not None,409)
            obj=parse(raw)
            require(type(obj) is dict and set(obj)=={'base','before','after','immediate','undamped'}
                    and all(number(v,0,100) for v in obj.values()))
            record=json.dumps(obj,sort_keys=True)
            require(row['metrics'] in (None,record),409)
            db.execute('UPDATE b4_rounds SET metrics=? WHERE id=? AND turn=?',(record,key,turn))
            return b'',{}
        require(len(raw)==SIZE)
        digest=hashlib.sha256(raw).hexdigest()
        if version is None:
            v=np.frombuffer(raw,'<f4')
            require(np.isfinite(v).all() and np.abs(v).max()<=.002)
            norm=float(np.sqrt(np.sum(v.astype('float64')**2)))
            require(0<norm<=.12)
            lag=current-row['base']
            weight=1/(1+lag/SPEC['half_steps'])
            prev=np.frombuffer(snapshot(db,current),'<f4')
            updated=prev+np.float32(weight)*v
            require(np.abs(updated).max()<=.1)
            version=current+1
            db.execute("INSERT INTO b4_models VALUES(?,?)",(version,updated.astype('<f4').tobytes()))
            db.execute('UPDATE b4_rounds SET applied=?,finished=?,digest=?,norm=? WHERE id=? AND turn=?',
                       (version,time.time(),digest,norm,key,turn))
            if replay:
                # Only first acceptance may request one independent local check.
                db.execute('INSERT INTO b4_replays(id,turn,delta) VALUES(?,?,?)',(key,turn,raw))
        else:
            require(row['digest']==digest,409)
        return snapshot(db,version-1)+snapshot(db,version),{'X-Applied':str(version),'X-Base':str(row['base'])}


def report(db,key):
    row=db.execute("SELECT stamp,record FROM b4_trials WHERE id=?",(key,)).fetchone()
    if not row:
        return None
    data=json.loads(row['record'])
    data.update(measured_at=row['stamp'],exchanges=[])
    for r in db.execute("SELECT * FROM b4_rounds WHERE id=? ORDER BY turn",(key,)):
        item=dict(turn=r['turn'],block=r['block'],base=r['base'],applied=r['applied'])
        if r['applied'] is not None:
            lag=r['applied']-1-r['base']
            item.update(lag=lag,weight=1/(1+lag/SPEC['half_steps']),norm=r['norm'],
                        seconds=round(r['finished']-r['started'],2))
        if r['metrics']:
            m=json.loads(r['metrics'])
            item.update(ce=m,change=m['after']-m['before'],damping_effect=m['after']-m['undamped'],
                        immediate_change=m['immediate']-m['base'])
        data['exchanges'].append(item)
    return data


def register(router,store,auth,slots):
    init(store)
    allow_replay=os.getenv('SENECA_LAB_REPLAY')=='1'
    @router.post('/b4/{op}/{turn}')
    async def exchange(op:str,turn:int,req:Request):
        key=auth(req)
        limit={'trials':16384,'base':0,'delta':SIZE,'metrics':1024}.get(op)
        # A proxy can omit Content-Length on the empty base POST. The stream
        # check below still rejects any body bytes, even without that header.
        length=req.headers.get('content-length','0' if op=='base' else '')
        require(limit is not None and re.fullmatch('[0-9]{1,7}',length) and int(length)<=limit
                and not req.headers.get('content-encoding'),413)
        if slots.locked():
            raise HTTPException(503,'Busy')
        async with slots:
            await asyncio.to_thread(store.status,key)
            async def read():
                buf=bytearray()
                async for part in req.stream():
                    require(len(buf)+len(part)<=limit,413)
                    buf.extend(part)
                require(len(buf)==int(length))
                return bytes(buf)
            try:
                payload=await asyncio.wait_for(read(),60)
            except asyncio.TimeoutError:
                raise HTTPException(408,'Timeout')
            replay=allow_replay and req.headers.get('x-seneca-replay')=='controls-v1'
            content,headers=await asyncio.to_thread(transact,store,key,op,turn,payload,replay)
            return Response(content,headers={'Cache-Control':'private, no-store',**headers},
                            media_type='application/octet-stream')
