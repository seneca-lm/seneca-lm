"""Small, opt-in performance reports. Separate from jobs, replays and publication."""
import asyncio
import hashlib
import hmac
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from typing import Annotated, Literal

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from seneca.coordinator.lab_intake import ASSIGNMENT, STUDY, TRAINER_455

MAX_BYTES = 8192
POLICY = 'private-compare-v1'
INPUT = '2491321af36b74dbf1f16d82861bfdd09d4fd410336c28d5b252bf0c072751a6'
Version = Annotated[str, Field(pattern=r'^(absent|unknown|unavailable|[0-9][0-9a-zA-Z.+_-]{0,59})$')]
Duration = Annotated[float, Field(gt=0, le=900)]


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Measurement(Strict):
    gpu: str = Field(pattern=r'^(?:RTX|RX|W|R|A|L)[0-9]{2,4}(?:TI|XTX|XT|SUPER)?$|^(?:NVIDIA|AMD)$')
    backend: Literal['CUDA','ROCM']
    platform: Literal['Windows','Linux']
    kernel: Literal['torch','fla']
    precision: Literal['bf16']
    torch: Version
    triton: Version
    fla: Version
    bits: Version
    compiled: bool
    serial: bool
    head: bool
    offload: bool
    loss_ckpt: bool
    attention: Literal['sdpa','sdpa_expanded','sdpa_host','sdpa_chunkbwd','chunked','flash_metal']
    ckpt: int = Field(ge=0,le=28)
    chunk: int = Field(ge=1,le=65536)
    resident: int = Field(ge=0,le=20)
    capacity_mib: int = Field(ge=1024,le=2**20)
    peak_mib: int = Field(gt=0,le=2**20)
    budget_mib: int = Field(gt=0,le=2**20)
    compile_s: float = Field(ge=0,le=900)
    warmup_s: float = Field(ge=0,le=900)
    window_s: list[Duration] = Field(min_length=3,max_length=3)
    ce: float = Field(gt=0,lt=100)
    tok_s: float = Field(gt=0,lt=1e6)


class Comparison(Strict):
    mode: Literal['kernel-only','fresh-install','isolated-install','existing-runtime']
    protocol: Literal['compare-4.5-v1']
    model: str
    dataset: str
    client: str
    sample: str
    runs: dict[str, Measurement]


def validate(raw):
    data = Comparison.model_validate_json(raw)
    runs = data.runs
    expected = {'before','after'} if data.mode=='kernel-only' else {'before','control','after'}
    if data.client not in (ASSIGNMENT['client'],TRAINER_455):
        raise ValueError
    if set(runs)!=expected or data.sample!=INPUT or any(
            getattr(data,k)!=ASSIGNMENT[k] for k in ('model','dataset')):
        raise ValueError
    final = runs['after']
    control = runs.get('control',runs['before'])
    if any(getattr(control,k)!=getattr(final,k) for k in ('torch','triton','bits','fla')):
        raise ValueError
    if final.fla!='0.6.2' or not final.triton[0].isdigit():
        raise ValueError
    for name,r in runs.items():
        if (r.kernel!=('fla' if name=='after' else 'torch')
                or any(getattr(r,k)!=getattr(final,k) for k in ('gpu','backend','platform','capacity_mib'))
                or r.peak_mib>r.capacity_mib or r.budget_mib>r.capacity_mib
                or not math.isclose(r.tok_s,196608/sum(r.window_s),abs_tol=.01)):
            raise ValueError
    return json.dumps(data.model_dump(),sort_keys=True,separators=(',',':'),allow_nan=False)


def record(home, payload, origin):
    now = int(time.time())
    key = hashlib.sha256(payload.encode('ascii')).hexdigest()
    with closing(sqlite3.connect(home/'comparisons.sqlite3', timeout=3)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('''CREATE TABLE IF NOT EXISTS comparisons (
            id TEXT PRIMARY KEY, created INTEGER, origin TEXT, payload TEXT)''')
        db.execute('DELETE FROM comparisons WHERE created < ?', (now-30*86400,))
        db.execute("UPDATE comparisons SET origin=NULL WHERE created < ? AND origin IS NOT NULL", (now-86400,))
        if db.execute('SELECT 1 FROM comparisons WHERE id=?',(key,)).fetchone():
            return
        if (db.execute('SELECT count(*) FROM comparisons WHERE origin=?',(origin,)).fetchone()[0]>=8
                or db.execute('SELECT count(*) FROM comparisons').fetchone()[0]>=4096):
            raise HTTPException(429,'Comparison intake busy.')
        db.execute('INSERT INTO comparisons VALUES(?,?,?,?)',(key,now,origin,payload))


def register(router, inbox, salt, answer):
    slots = asyncio.Semaphore(3)

    @router.post('/compare')
    async def receive(req: Request):
        if not inbox.public or req.headers.get('x-seneca-study')!=STUDY or req.headers.get('x-seneca-consent')!=POLICY:
            raise HTTPException(403,'Private comparison consent required.')
        length = req.headers.get('content-length','')
        if (not re.fullmatch('[1-9][0-9]{0,3}',length) or int(length)>MAX_BYTES
                or req.headers.get('content-encoding') or req.headers.get('content-type')!='application/json'):
            raise HTTPException(413,'Expected a small JSON report.')
        if slots.locked():
            raise HTTPException(503,'Busy.')
        async with slots:
            async def read():
                buf = bytearray()
                async for block in req.stream():
                    if len(buf)+len(block)>int(length):
                        raise HTTPException(413,'Unexpected size.')
                    buf.extend(block)
                if len(buf)!=int(length):
                    raise HTTPException(400,'Wrong length.')
                return bytes(buf)
            try:
                payload = validate(await asyncio.wait_for(read(),timeout=10))
            except (ValueError,ValidationError,asyncio.TimeoutError):
                raise HTTPException(400,'Invalid comparison.') from None
            host = req.client.host if req.client else 'unknown'
            if host in ('127.0.0.1','::1'):
                host = req.headers.get('cf-connecting-ip',host)
            origin = hmac.new(salt.encode(), ('compare:'+host).encode(), 'sha256').hexdigest()
            await asyncio.to_thread(record,inbox.home,payload,origin)
        return answer(dict(study=STUDY,comparison=POLICY))
