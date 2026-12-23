"""CountSketch on the decoded SPK3 base including its dense controls, excluding the Q4 tail."""
import gzip, json, struct, math, hashlib
from protocol import N

def measure(path, spk3):
    import numpy as np
    sums = np.zeros(N, np.float64)
    sq = 0.
    def add(idx, val):
        nonlocal sq
        if not np.isfinite(val).all():
            raise ValueError("Non-finite delta")
        sq += float(np.sum(np.square(val,dtype=np.float64)))
        h = idx.astype(np.uint32) + np.uint32(738753)
        h ^= h >> 16
        h *= np.uint32(0x7feb352d)
        h ^= h >> 15
        h *= np.uint32(0x846ca68b)
        h ^= h >> 16
        sums[:] += np.bincount((h & (N-1)).ravel().astype(np.int32),
                     weights=np.where(h >> 31,val,-val).ravel(),minlength=N)
    rows = spk3.COMPACT // 4096
    with gzip.open(path,'rb') as f:
        size, = struct.unpack('<I',f.read(4))
        m = json.loads(f.read(size))
        if m['baseBytes'] != spk3.block_bytes() or m['engramCodec'] != 'q4' or m['engramSparseCount'] <= 0:
            raise ValueError('Unexpected packet')
        digest = hashlib.sha256()
        def payload(n):
            buf = f.read(n)
            digest.update(buf)
            return buf
        _, ctrl, scale = spk3.unpack(payload(spk3.PREFIX),spk3.MODEL)
        if scale != 1 or struct.unpack('<4s5I',payload(24)) != (b'SPK2',4096,rows,spk3.COMPACT,256,256):
            raise ValueError('Wrong SPK3 layout')
        add(spk3.COMPACT + np.arange(spk3.CONTROLS),ctrl)
        for start in range(0,rows,2048):
            count = min(rows-start,2048)
            block = np.frombuffer(payload(count*584),np.uint8).reshape(count,584)
            ix = block[:,:512].view('<u2')
            if ix.max() >= 4096:
                raise ValueError('Index out of bounds')
            codes = ((block[:,512:576,None] >> np.array([0,2,4,6],np.uint8))&3).reshape(count,256)
            v = np.take_along_axis(block[:,576:].view('<f2'),codes,axis=1).astype('f')
            add(ix + np.arange(start,start+count,dtype=np.uint32)[:,None]*4096,v)
        while payload(1<<20):
            pass  # finish gzip CRC
    if not sq or not np.isfinite(sums).all():
        raise ValueError('Empty or invalid SPK3 update')
    return math.sqrt(sq), sums.astype('<f4').tobytes(), digest.hexdigest()
