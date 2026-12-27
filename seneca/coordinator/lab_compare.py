"""Compare all decoded SPK3 coordinates and Q4 rows before admitting a lab update."""
from itertools import chain
import math

from seneca.full_wire import SPEC, slices


def compare(original, replay):
    """L2 norms include every nonzero, dot products only intersecting coordinates.

    Compare raw deltas on identical 8- or 40-microstep assignments. There is no
    step-count correction or staleness weighting before the decision.
    """
    import numpy as np
    sums = {part: [0.,0.,0.] for part in ('controls','sparse','engram')}

    def energy(x):
        return float(np.einsum('i,i->',x.ravel(),x.ravel(),dtype='d'))

    def dot(a,b):
        return float(np.einsum('i,i->',a.ravel(),b.ravel(),dtype='d'))

    left,right = slices(original),slices(replay)
    while True:
        table,ix,a = next(left)
        other,jx,b = next(right)
        if table != other:
            raise ValueError('Different model layouts')
        if table:
            break
        if isinstance(ix,slice):
            if ix!=jx:
                raise ValueError('Different control spans')
            part = 'controls'
            product = dot(a,b)
        else:
            # Sorted offsets belong to the same group of 4,096-wide blocks.
            part = 'sparse'
            if np.array_equal(ix,jx):
                product = dot(a,b)
            else:
                at = np.searchsorted(jx,ix).clip(max=len(jx)-1)
                keep = jx[at]==ix
                product = dot(a[keep],b[at[keep]])
        total = sums[part]
        total[0] += energy(a)
        total[1] += energy(b)
        total[2] += product

    # Q4 row IDs may be permuted and the two packets may have different row
    # counts. Keep one bounded side only, never a dense model or embedding.
    rows = {}
    total = sums['engram']
    for _,ids,values in chain([(True,ix,a)],left):
        total[0] += energy(values)
        rows.update(zip(ids.tolist(),values))
    for _,ids,values in chain([(True,jx,b)],right):
        total[1] += energy(values)
        for key,row in zip(ids.tolist(),values):
            if key in rows:
                total[2] += dot(rows[key],row)

    sums['spk3'] = [x+y for x,y in zip(sums['controls'],sums['sparse'])]
    sums['all'] = [x+y for x,y in zip(sums['spk3'],sums['engram'])]
    report = {}
    for name,(aa,bb,ab) in sums.items():
        if not (aa>0 and bb>0 and all(map(math.isfinite,(aa,bb,ab)))):
            raise ValueError('Empty or non-finite '+name+' update')
        cosine = min(1.,max(-1.,ab/math.sqrt(aa*bb)))
        ratio = math.sqrt(max(aa,bb)/min(aa,bb))
        report[name] = dict(cosine=cosine,ratio=ratio,
                            passed=cosine>=SPEC['min_cosine'] and ratio<=SPEC['max_norm_ratio'])
    return report
