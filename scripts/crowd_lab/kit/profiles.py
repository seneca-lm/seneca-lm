"""Beta 4 calibration. Probes never write an update into the reference test."""
import json
from pathlib import Path

PROBES = ('torch-matched','fla-matched','torch-production','fla-tuned','torch-tuned','fla-lean','torch-lean')
TRIAL = 16
FP32 = ('torch-fp32', 'torch-mps', 'torch-cpu')
ASYNC_PROFILES = tuple(k for k in PROBES if k != 'torch-production') + FP32

COMPARE = 32  # Local only. One warm-up and three timed optimizer windows.
ROUNDS = 3
CONTROL_COUNT = 151441
LAB = dict(version=4, probes=TRIAL, controls=CONTROL_COUNT, exchanges=ROUNDS,
           steps_per_exchange=8, blocks=72, half_steps=32, profile='4.49-fixed-v1')

def precision(case):
    return 'fp32' if case in FP32 or case == 'torch-production' else 'bf16'

def settings(case, budget, total, gpu, backend, *, legacy=False):
    kernel, variant = case.split('-')
    small = total < 15 or budget < 13.13
    if variant == 'cpu' or (variant == 'mps' and legacy):
        return dict(serial=True,compile=False,ckpt=28,chunk=128)
    if variant in ('production', 'fp32', 'mps') or (variant == 'tuned' and not legacy):
        # The pinned production planner makes its own placement and compile decisions.
        return dict(serial=False,compile=True,ckpt=None,chunk=None)
    if variant == 'lean':
        return dict(serial=True,compile=False,ckpt=28,chunk=32 if budget<9 else 64)
    if variant == 'matched':
        return dict(serial=small,compile=False,ckpt=28,chunk=32 if budget<6 else 64 if budget<9 else 128)
    if variant != 'tuned':
        raise ValueError('Unknown profile')
    if small:
        return dict(serial=True,compile=False,ckpt=28,chunk=64 if budget<6 else 128 if budget<9 else 256)
    if gpu=='R9700' and backend=='ROCM' and budget>=28.8 and kernel=='fla':
        return dict(serial=False,compile=False,ckpt=8,chunk=1024)
    return dict(serial=False,compile=True,ckpt=16 if budget>=24 else 28,
                chunk=512 if budget>=22 else 256)


def mps_plan(client, policy):
    """Match the live FP32 cohort's planner inputs for two 4096-token rows."""
    if policy['serial']:
        return 'adamw32', True
    opt = client.optim_capability._predict_optim('MPS')
    estimate = client.batch_sizing.recommend_batch_size_v17(4096, force_mode=opt)
    return opt, client.placement._cohort_predegrade(2, estimate)

def rank(trials):
    # Reject interrupted runs, FP32 controls and over-budget probes when a safer run exists.
    rows=[(k,v) for k,v in trials.items() if k in PROBES and k!='torch-production' and v['status']=='ok']
    def key(item):
        _,v=item
        margin=v['budget_mib']-v['peak_mib']
        return (margin >= 128, v['tok_s'] if margin>=128 else margin, v['tok_s'])
    return [k for k,v in sorted(rows,key=key,reverse=True)]

def describe(folder):
    lines=[]
    good={}
    for case in PROBES:
        path=Path(folder)/case/'trial.json'
        if not path.exists():
            continue
        r=json.loads(path.read_text('ascii'))
        if r['status']=='ok':
            good[case]=r
            detail=f"{r['tok_s']:,.0f} tok/s  {r['peak_mib']/1024:.2f} GiB  CE {r['ce']:.4f}"
        else:
            detail=r['status']
        label='Torch FP32 (4.60)' if case=='torch-production' else 'BF16 '+case.replace('-',' ')
        lines.append(f"{label:19} {detail}")
    if 'fla-matched' in good and 'torch-matched' in good:
        a,b=good['fla-matched'],good['torch-matched']
        attrs=('serial','ckpt','chunk','resident','head','loss_ckpt','attention','offload','compiled')
        if all(a[k]==b[k] for k in attrs):
            lines.append(f"BF16 FLA / Torch speed: {a['tok_s']/b['tok_s']:.2f}x on matched plans.")
        else:
            lines.append('Memory or attention settings differed. Compare the full configurations.')
    return '\n'.join(lines)
