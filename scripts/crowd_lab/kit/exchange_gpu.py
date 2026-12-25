"""Local half of an asynchronous control update. No network or credentials."""
import json
import time

import numpy as np
import torch

from profiles import CONTROL_COUNT


@torch.no_grad()
def place(items, offsets):
    pos = 0
    for p, original in items:
        end = pos + p.numel()
        p.copy_((original + offsets[pos:end]).view_as(p))
        pos = end


def vector(path):
    raw = path.read_bytes()
    if len(raw) != CONTROL_COUNT * 4:
        raise ValueError('Wrong state size')
    x = torch.from_numpy(np.frombuffer(raw, '<f4').copy())
    if not torch.isfinite(x).all() or x.abs().max() > .1:
        raise ValueError('Out of bounds')
    return x


def load_controls(out, model, spk3):
    offset, spans, items = 0, [], []
    for _, p in model.core_named_parameters():
        if p.numel() <= spk3.MAX_CONTROL_SIZE:
            spans.append((offset, p.numel()))
            items.append((p, p.detach().reshape(-1).cpu().float().clone()))
        offset += p.numel()
    spk3.layout_bytes(spans)
    if offset != spk3.MODEL or spk3.CONTROLS != CONTROL_COUNT:
        raise ValueError('Model layout changed')
    base = vector(out/'base.bin')
    place(items, base)
    return items, base


@torch.no_grad()
def finish(out, model, controls, iw, ie, root, chunk):
    items, base = controls
    delta = torch.cat([p.detach().reshape(-1).cpu().float()-orig for p, orig in items]) - base
    if not torch.isfinite(delta).all() or not 0 < delta.norm() <= .12 or delta.abs().max() > .002:
        raise ValueError('Unstable control update')
    temp = out/'delta.tmp'
    temp.write_bytes(delta.numpy().astype('<f4').tobytes())
    temp.replace(out/'delta.bin')
    if (out/'replay').is_file():
        # A local verifier never submits or applies its recomputation.
        return
    # Restore the common, pinned non-control parameters before comparing versions.
    model.load_base_weights(iw)
    model.engram.table.weight.copy_(ie.view_as(model.engram.table.weight))
    model.eval()
    row = np.fromfile(root/'windows.bin', dtype='<u2', count=4097, offset=1199*4097*2)
    row = torch.from_numpy(row.astype(np.int64)).view(1,-1)
    def score(state):
        place(items, state)
        with torch.autocast(device_type=model.main_device.type, dtype=torch.bfloat16):
            model.forward_loss(row[:,:-1], row[:,1:], sl=4096, stream_dtype=torch.bfloat16, loss_chunk=chunk)
        return float(model.last_next_token_ce)
    base_ce = score(base)
    immediate = score(base + delta)
    end = time.monotonic() + 180
    while not (out/'accepted.json').exists():
        if time.monotonic() > end:
            raise TimeoutError('Relay timeout')
        time.sleep(.25)
    prior = vector(out/'prior.bin')
    applied = vector(out/'applied.bin')
    lag = json.loads((out/'accepted.json').read_text('ascii'))['lag']
    before = score(prior) if lag else base_ce
    full = score(prior + delta) if lag else immediate
    after = score(applied) if lag else immediate
    scores = dict(base=base_ce, immediate=immediate, before=before, undamped=full, after=after)
    temp = out/'scores.tmp'
    temp.write_text(json.dumps(scores, allow_nan=False), encoding='ascii')
    temp.replace(out/'scores.json')
