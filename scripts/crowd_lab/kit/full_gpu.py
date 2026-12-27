"""Replay the accepted journal on CPU before loading the local model."""
import gzip
import json
import os
import struct
import shutil
from contextlib import contextmanager

from full_wire import BASE, CentroidOutlier, decode, weight, LONG, MODEL, SNAP_BYTES
from protocol import sha


@contextmanager
def constant_centroids(spk2, steps):
    """Canonicalise unused SPK2 entries only in the isolated 40-step worker."""
    if steps != LONG['steps']:
        yield
        return
    import numpy as np
    original = spk2._quantise_2bit_stat

    def quantise(values):
        codes, cents = original(values)
        # The pinned 4.60 trainer substitutes sigma=1 for zero spread.
        # Its empty bins then exceed the wire limit even for all-zero data.
        # Retain every referenced value and let the usual decoder check it.
        if codes.size and np.all(values == values[0]) and np.isfinite(cents).all():
            unused = np.ones(cents.size, dtype=bool)
            unused[codes] = False
            cents[unused] = 0
        return codes, cents

    spk2._quantise_2bit_stat = quantise
    try:
        yield
    finally:
        spk2._quantise_2bit_stat = original


def protect_controls(optimizers, steps, control_size, *, gpu=None, backend=None, case=None, budget=0):
    """Keep FP32 Adam moments for every SPK3 control in the 40-step pilot.

    AdamW8bit normally switches to quantized moments at 4096 elements.
    That includes some of the protected controls. Make the cutoff follow
    the encoder before the first step, without changing any packet limit.
    """
    if steps != LONG['steps']:
        return
    # The full-size R9700 FLA plan can produce an out-of-range SPK2
    # centroid after five optimizer steps. Allow the same higher precision
    # as a verifier retry only where the extra optimizer state fits.
    roomy = (backend=='ROCM' and gpu=='R9700' and case=='fla-tuned' and budget>=28.8)
    if roomy or os.environ.get('SENECA_VERIFIER_FP32_MOMENTS') == '1':
        control_size = MODEL
        print('Async | Using FP32 Adam moments for the base model. Training remains BF16.',flush=True)
    for opt in optimizers:
        if '8bit' not in type(opt).__name__:
            continue
        if backend == 'MPS':
            # MpsAdamW8bit reads the cutoff from each parameter group,
            # unlike bitsandbytes. Protect controls before allocating state.
            for group in opt.param_groups:
                limit = group['min_8bit_size']
                if type(limit) is not int or limit < 0:
                    raise ValueError('Unsupported Metal AdamW8bit state threshold')
                group['min_8bit_size'] = max(limit, control_size + 1)
            continue
        limit = opt.args.min_8bit_size
        if type(limit) is not int or limit < 0:
            raise ValueError('Unsupported AdamW8bit state threshold')
        opt.args.min_8bit_size = max(limit, control_size + 1)


def replay(wd, initial, engram):
    import torch
    spec = json.loads((wd/'pilot.json').read_text('ascii'))
    # Never modify the mapped checkpoint. The updated copies also become
    # the baseline used by the SPK3 encoder after local training.
    snapshot = spec.get('snapshot')
    if snapshot:
        raw = wd/'snapshot.bf16'
        if (raw.stat().st_size != SNAP_BYTES or sha(raw) != snapshot['sha'] or
                SNAP_BYTES != 2 * (initial.numel() + engram.numel())):
            raise ValueError('Damaged BF16 snapshot')
        # A private copy-on-write mapping keeps the shared cache immutable.
        mapped = torch.from_file(str(raw), shared=False, size=SNAP_BYTES//2, dtype=torch.bfloat16)
        base = mapped[:initial.numel()]
        table = mapped[initial.numel():].view(-1,512)
        for part in mapped.split(4<<20):
            if not torch.isfinite(part).all():
                raise ValueError('Invalid BF16 snapshot')
    else:
        base = initial.clone().view(-1)
        table = engram.clone().view(-1,512)
    first = snapshot['version']+1 if snapshot else 1
    for index, item in enumerate(spec['history'],first):
        if item['version'] != index:
            raise ValueError('Unexpected packet order')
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


def strip_container(path, out, steps):
    with gzip.open(path,'rb') as src, (out/'journal.bin').open('wb') as dest:
        size, = struct.unpack('<I',src.read(4))
        if not 0 < size < 65536:
            raise ValueError('Invalid header')
        meta = json.loads(src.read(size))
        if meta['baseBytes']!=BASE or meta['engramCodec']!='q4' or steps not in (8, LONG['steps']) or meta['actualSteps']!=steps:
            raise ValueError('Pilot requires SPK3 and Q4')
        shutil.copyfileobj(src,dest,1024**2)
    with (out/'journal.bin').open('rb') as packet:
        decode(packet)

def window_indices(block, steps):
    """Fixed disjoint groups of eight within a pass, shuffled on each pass."""
    if type(block) is not int or steps not in (8, LONG['steps']):
        raise ValueError('Wrong pilot block')
    if steps == 8:
        if not 0 <= block < 24:
            raise ValueError('Wrong pilot block')
        return range(16+block*8,24+block*8)
    if not 0 <= block < LONG['assignments']:
        raise ValueError('Wrong async block')
    # 584 usable microsteps = 73 optimizer windows. Reuse the pinned test
    # corpus without reading past its end or changing verifier input order.
    result = []
    for i in range(block * (steps//8), (block+1) * (steps//8)):
        epoch, slot = divmod(i, 73)
        start = 16 + 8*((slot*(17+epoch) + 31*epoch) % 73)
        result.extend(range(start,start+8))
    return result
