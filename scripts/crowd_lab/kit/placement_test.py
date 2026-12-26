"""Beta 4.7 local memory experiments for the frozen v1.7 model."""
from profiles import COMPARE, PROBES
from protocol import STEPS

# The eight shared blocks run twice. Prioritize DeltaNet blocks, then shared GQA.
ORDER = (6, 7, 8, 10, 11, 12, 9, 13, 0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19)
# Parameter counts for the pinned model. FP32 weights + gradients + 8-bit Adam.
PARAMS = (25955520,) + (25955521,)*5 + (31912064,)*3 + (25964737,) + (31912064,)*3 + (25964737,) + (25955521,)*6
MIB = 1024**2
GUARD = 512
TILES = (32, 64, 128, 256, 512, 1024)


def validate(spec, n, case, *, pilot=False):
    valid_steps = (COMPARE,*STEPS)
    if pilot:
        from full_wire import LONG
        valid_steps = (LONG['steps'],)
    if (type(spec) is not dict or n not in valid_steps or
            case not in (*PROBES,'auto-bf16') or case=='torch-production'):
        raise ValueError('Invalid placement experiment')
    if pilot and case=='auto-bf16':
        raise ValueError('Async requires the calibrated BF16 profile')
    if spec.get('mode')=='live':
        if n!=COMPARE or set(spec)!={'mode','compiled'} or type(spec['compiled']) is not bool:
            raise ValueError('Fixed comparison must use the measured compilation mode')
        return
    if spec.get('mode') in ('baseline','legacy','native'):
        if set(spec)!={'mode'} or n!=COMPARE:
            raise ValueError('Control runs are local only')
        return
    if (spec.get('mode')!='candidate' or set(spec)!={'mode','resident','chunk','head','serial','required_mib'}
            or type(spec['resident']) is not int or not 1<=spec['resident']<=20
            or type(spec['chunk']) is not int or spec['chunk'] not in TILES
            or type(spec['head']) is not bool or type(spec['serial']) is not bool
            or type(spec['required_mib']) is not int or not GUARD<=spec['required_mib']<=2**20):
        raise ValueError('Invalid memory plan')


def fixed_mib(serial, chunk, head):
    # Same 2 x 4096 training batch in both cases. Serial execution only
    # retains one row of activations, and a streamed head is never resident.
    rows = 1 if serial else 2
    activations = rows * 4096 * (28 * 1536 + 1536 * 10 + 4352 * 2) * 2
    logits = chunk * 65536 * 4 * 2
    vocab = 65536 * 1536 * (10 if head else 4)
    other = (1536 * 1536 * 2 + 1536 * 512) * 10
    return (activations + logits + vocab + other + 4 * max(PARAMS)) / MIB


def block_mib(indices):
    return sum(PARAMS[i] for i in indices) * 10 / MIB


def candidate(row, previous=None):
    """Bound each new probe by both measured peak and a static training estimate."""
    count = row['resident']
    serial, head, chunk = row['serial'],row['head'],row['chunk']
    current = (ORDER if previous else tuple(range(20)))[:count]
    available = row['budget_mib'] - GUARD
    if row['peak_mib'] > available or row['offload'] or chunk not in TILES:
        return None
    if count==20:
        # Measure a larger CE tile separately on fully resident cards.
        if previous:
            return None
        tiles=[x for x in reversed(TILES) if x>chunk]
        if chunk>=512:
            tiles.append(chunk//2)
    else:
        tiles=[chunk]
    for tile in tiles:
        fixed = fixed_mib(serial, tile, head)
        growth = fixed - fixed_mib(serial, chunk, head)
        for k in range(min(count + (3 if previous else 2),20), max(1,count)-1, -1):
            if k==count and (previous or (count==20 and tile==chunk)):
                continue
            resident = block_mib(ORDER[:k])
            peak = max(fixed + resident, row['peak_mib'] + growth + resident - block_mib(current))
            if peak <= available:
                return dict(mode='candidate',resident=k,chunk=tile,head=head,serial=serial,
                            required_mib=int(peak + GUARD + .999))
    return None


def place(model, spec):
    # Called before optimizer creation and weight load. Never change parameter
    # registration order (which defines the SPK3 layout) or the training batch.
    blocks = list(model.blocks)
    if tuple(sum(p.numel() for p in b.parameters()) for b in blocks)!=PARAMS:
        raise ValueError('Unexpected block layout')
    model.gpu_layers = spec['resident']
    model.gpu_layer_set = set(ORDER[:model.gpu_layers])
    model.head_on_gpu = spec['head']
    model.serial_cohort_rows = spec['serial']
    model.loss_chunk_hint = spec['chunk']
    model._ckpt_order = tuple(model._ckpt_eff_order())
    model._place_modules()
    for i, block in enumerate(blocks):
        if any((p.device.type!='cpu') != (i in model.gpu_layer_set) for p in block.parameters()):
            raise ValueError('Block placement mismatch')
