"""Replay the accepted journal on CPU before loading the local model."""
import gzip
import json
import struct
import shutil

from full_wire import BASE, decode, weight
from protocol import sha


def replay(wd, initial, engram):
    import torch
    spec = json.loads((wd/'pilot.json').read_text('ascii'))
    # Never modify the mapped checkpoint. The updated copies also become
    # the baseline used by the SPK3 encoder after local training.
    base = initial.clone().view(-1)
    table = engram.clone().view(-1,512)
    for index, item in enumerate(spec['history'],1):
        path = wd/f'{index}.bin'
        if sha(path)!=item['sha']:
            raise ValueError('Damaged update')
        factor = weight(item['lag'])

        def add(is_table, ix, values):
            t = table if is_table else base
            if not isinstance(ix,slice):
                ix = torch.from_numpy(ix)
            t[ix] = (t[ix].float()+torch.from_numpy(values.copy())*factor).to(t.dtype)

        with path.open('rb') as packet:
            decode(packet, add)
    return base, table.reshape_as(engram)


def strip_container(path, out):
    with gzip.open(path,'rb') as src, (out/'journal.bin').open('wb') as dest:
        size, = struct.unpack('<I',src.read(4))
        if not 0 < size < 65536:
            raise ValueError('Invalid header')
        meta = json.loads(src.read(size))
        if meta['baseBytes']!=BASE or meta['engramCodec']!='q4' or meta['actualSteps']!=8:
            raise ValueError('Pilot requires SPK3 and Q4')
        shutil.copyfileobj(src,dest,1024**2)
    with (out/'journal.bin').open('rb') as packet:
        decode(packet)
