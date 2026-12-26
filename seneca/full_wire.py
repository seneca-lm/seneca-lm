"""Fixed Crowd-v1.7 SPK3 + Q4 journal. No metadata, gzip or object deserialization.

The server checks each numeric packet. The client repeats the same checks while
replaying the bounded journal from its pinned initial BF16 checkpoint.
"""
import hashlib
import struct


MODEL = 661_049_233
CONTROLS = 151_441
ROWS = (MODEL - CONTROLS) // 4096
LAYOUT = '4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab'
BUCKETS = 683_593
BASE = 8 + 992 + CONTROLS * 4 + 24 + ROWS * 584
LIMIT = BASE + (BUCKETS // 10) * 268
SPEC = dict(protocol=2, pilot='v17-spk3-q4-8-verified', turns=3, steps=8, versions=6,
            half_steps=32, part=4*1024**2, lifetime=86400,
            min_cosine=0.5, max_norm_ratio=4.0)


# Protocol 2 remains frozen for the signed 4.52 client.
LONG = dict(SPEC, protocol=3, pilot='v17-spk3-q4-40', steps=40, versions=102,
            lifetime=28*86400, assignments=204, interval=16)
SNAP_BYTES = 2 * (MODEL + BUCKETS * 512)


def weight(lag):
    if type(lag) is not int or not 0 <= lag < LONG['versions']:
        raise ValueError('Bad lag')
    return SPEC['half_steps'] / (SPEC['half_steps'] + lag)


class CentroidOutlier(ValueError):
    """Finite SPK2 levels outside the wire limit. The packet is invalid."""


def bounded(x, limit):
    import numpy as np
    if not np.isfinite(x).all() or np.abs(x).max() > limit:
        raise ValueError('Unstable numeric values')


def decode(file, add=None):
    """Emit disjoint sparse slices in model order. Discard local tensors on any error."""
    for is_table, ix, values in slices(file, indices=add is not None):
        if add:
            add(is_table, ix, values)


def slices(file, indices=True):
    """Consume to exhaustion to validate the entire packet, including its Q4 tail."""
    import numpy as np
    size = file.seek(0, 2)
    file.seek(0)
    count, remainder = divmod(size-BASE, 268)
    if remainder or not BASE < size <= LIMIT:
        raise ValueError('Wrong packet size')
    if file.read(8) != struct.pack('<4sf', b'SPK3', 1.0):
        raise ValueError('Bad control header')
    layout = file.read(992)
    if hashlib.sha256(layout).hexdigest() != LAYOUT:
        raise ValueError('Wrong layout')
    ctrl = np.frombuffer(file.read(CONTROLS*4), '<f4')
    bounded(ctrl, .002)
    spans = np.frombuffer(layout, '<u4').reshape(-1,2).astype(np.int64)
    ends = np.cumsum(spans[:,1])
    if ends[-1] != CONTROLS or not 0 < np.linalg.norm(ctrl) <= .12:
        raise ValueError('Invalid controls')
    if indices:
        for (start, length), end in zip(spans, ends):
            yield False, slice(start, start+length), ctrl[end-length:end]
    if file.read(24) != struct.pack('<4s5I', b'SPK2', 4096, ROWS, ROWS*4096, 256, 256):
        raise ValueError('Wrong base geometry')
    # Compact offsets skip every control span, including adjacent spans.
    cuts = spans[:,0] - (ends - spans[:,1])
    shifts = np.r_[0, ends]
    energy = 0.
    for offset in range(0, ROWS, 2048):
        n = min(2048, ROWS-offset)
        block = np.frombuffer(file.read(n*584), 'u1').reshape(n,584)
        idx = block[:,:512].view('<u2')
        if idx.max() >= 4096 or (idx[:,1:] <= idx[:,:-1]).any():
            raise ValueError('Invalid sparse indices')
        cents = block[:,576:].view('<f2').astype('f')
        try:
            bounded(cents, .01)
        except ValueError as exc:
            if np.isfinite(cents).all():
                raise CentroidOutlier(str(exc)) from exc
            raise
        codes = ((block[:,512:576,None] >> np.array([0,2,4,6], 'u1')) & 3).reshape(n,256)
        values = np.take_along_axis(cents, codes, axis=1)
        energy += float(np.sum(values*values, dtype='d'))
        if indices:
            compact = (idx + np.arange(offset,offset+n,dtype=np.int64)[:,None]*4096).ravel()
            yield False, compact + shifts[np.searchsorted(cuts, compact, side='right')], values.ravel()
    if not 0 < energy <= 16:
        raise ValueError('Invalid base norm')
    rows = np.frombuffer(file.read(count*4), '<u4').astype(np.int64)
    if rows.max() >= BUCKETS or len(np.unique(rows)) != count:
        raise ValueError('Invalid Engram rows')
    energy = 0.
    for offset in range(0,count,2048):
        n = min(2048,count-offset)
        block = np.frombuffer(file.read(n*264), 'u1').reshape(n,264)
        scale = block[:,:8].view('<f2').astype('f')
        bounded(scale, .001)
        codes = ((block[:,8:,None] >> np.array([0,4], 'u1')) & 15).reshape(n,4,128)
        if (scale < 0).any() or not codes.min():
            raise ValueError('Invalid Q4')
        values = ((codes.astype('f')-8)*scale[:,:,None]).reshape(n,512)
        energy += float(np.sum(values*values, dtype='d'))
        if indices:
            yield True, rows[offset:offset+n], values
    if not 0 < energy <= 16 or file.read(1):
        raise ValueError('Invalid Engram norm')
