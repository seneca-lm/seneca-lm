"""Run local profiles, a shared control experiment and the fixed reference task."""
import json
import os

from live_view import summary
from online import Relay, send, save, Nope
from profiles import TRIAL, ROUNDS, describe, rank
from protocol import STEPS
from session import complete, invoke


def collect(result):
    fields = ('steps','capacity_mib','budget_mib','peak_mib','ckpt','chunk','resident')
    trial = {k:result.get(k,0) for k in fields}
    trial.update(status=result['status'], phase=result.get('phase','optimizer'),
                 serial=result.get('serial',False))
    if trial['status']=='ok':
        for k in ('tok_s','ce','compile_s','warmup_s','seconds','head','compiled','loss_ckpt','attention','offload'):
            trial[k]=result[k]
    return trial


def calibrate(root, launch):
    results={}
    gpu=None
    def probe(case):
        nonlocal gpu
        dest=root/case
        file=dest/'trial.json'
        r=json.loads(file.read_text('ascii')) if file.is_file() else None
        # A previous launch may have stopped before setup. Once the profile is
        # saved its trials are fixed for the shared exchanges and the upload.
        if r is None or (case=='fla-matched' and r.get('status')=='unavailable'
                         and not (root/'profile.json').exists()):
            r=launch(dest,TRIAL,case)
            dest.mkdir(exist_ok=True,parents=True)
            save(file,r)
        if r.get('gpu'):
            if gpu and gpu!=r['gpu']:
                raise RuntimeError('GPU changed between probes. Use the same device to resume.')
            gpu=r['gpu']
        results[case]=collect(r)
        print(case, r['status'], flush=True)
        return results[case]

    for case in ('fla-matched','torch-matched'):
        probe(case)
    for kernel in ('fla','torch'):
        base=results[kernel+'-matched']
        if base['status']=='unavailable':
            continue
        if base['status']!='oom':
            tuned=probe(kernel+'-tuned')
        else:
            tuned=base
        if (base['status']!='ok' or tuned['status']!='ok'
                or min(r['budget_mib']-r['peak_mib'] for r in (base,tuned))<256):
            probe(kernel+'-lean')
    options=rank(results)
    if not options or (root/'torch-production'/'trial.json').is_file():
        # Preserve a historical result when resuming an existing upload.
        probe('torch-production')
    else:
        # Beta 4's wire format requires this slot. No synthetic measurements.
        results['torch-production']=collect(dict(status='unavailable',phase='startup'))
        print('BF16 succeeded. Skipping the FP32 comparison.',flush=True)
    if not gpu:
        raise RuntimeError('Device could not be identified. Check your GPU environment.')
    report=dict(gpu=gpu,os='Windows' if os.name=='nt' else 'Linux',trials=results,
                selected=options[0] if options else None)
    save(root/'profile.json',report)
    print(describe(root),flush=True)
    return report


def run(root, ticket, launch, mode='all', *, tune_memory=False, cache=None):
    print('\nGPU comparison. Matched BF16 and memory tuning.',flush=True)
    # Never attribute a resumed study's unkeyed trials to the current GPU.
    fresh = cache is not None and not any(root.glob('*/trial.json'))
    report=calibrate(root, launch)
    if fresh and report['selected']:
        cache.remember(report['selected'])
    if mode=='speed':
        if not report['selected']:
            raise RuntimeError('No BF16 probe completed.')
        return report['selected']
    send(ticket,'trials',0,json.dumps(report,sort_keys=True).encode('ascii'))
    best=report['selected']
    if best and mode in ('all','controls'):
        print('\n2/3  Shared controls. Selected BF16 profile:',best,flush=True)
        for turn in range(ROUNDS):
            dest=root/f'exchange-{turn}'
            if (dest/'exchange.json').exists():
                continue
            relay=Relay(ticket,dest,turn)
            relay.request_replay = mode=='controls'
            try:
                trial=launch(dest,8,best,relay)
            except Nope:
                if mode=='controls':
                    raise
                print('Shared trial interrupted. Continuing the independent reference test.',flush=True)
                break
            if not relay.done:
                if mode=='controls':
                    raise RuntimeError('Shared test incomplete.')
                print('Shared trial incomplete:',trial['status'],flush=True)
                break
    elif not best:
        print('No BF16 probe completed. Trying the smallest reference plan.',flush=True)
        best='torch-lean' if report['trials']['fla-matched']['status']=='unavailable' else 'fla-lean'
    if mode=='controls':
        if not report['selected']:
            raise RuntimeError('Shared test needs BF16.')
        return
    print('\n3/3  Fixed 24 and 600 step comparisons. Starting from the original weights.',flush=True)
    kernel=best.split('-')[0]
    choice=None
    if tune_memory and report['selected'] and not complete(root/'24',24):
        import tune
        choice=tune.compare(root/'memory-4.7',launch,best)
    elif tune_memory and complete(root/'24',24):
        print('Resuming with the original profile. No previous tuning is applied to a different device.')
    for n in STEPS:
        dest=root/str(n)
        if complete(dest,n):
            continue
        if n==600:
            chosen=root/'24'/'profile.txt'
            if chosen.exists():
                best=chosen.read_text('ascii')
        if choice:
            ok=launch(dest,n,best,tuning=choice['plan'],extra=choice['extra'])
            if ok is False:
                # The fixed reference starts from its original weights on every attempt.
                # Never reuse a partial update or stale optimizer after a failed placement.
                (root/'failure.json').replace(root/f'placement-retry-{n}.json')
                print('Memory test plan unavailable. Retrying this stage on the original plan.',flush=True)
                choice=None
        if not choice:
            ok=launch(dest,n,best)
        if ok is False:
            failure=root/'failure.json'
            event=json.loads(failure.read_text('ascii'))
            if event['status']=='oom' and not best.endswith('-lean'):
                best=kernel+'-lean'
                print('Out of memory. Restarting this stage with CPU offload and smaller loss tiles.',flush=True)
                failure.replace(root/f'oom-{n}.json')
                ok=launch(dest,n,best)
            if ok is False:
                break
        (dest/'profile.txt').write_text(best,encoding='ascii')


def results(root):
    sections=[describe(root)]
    local=root/'memory-4.7'/'comparison.json'
    if local.is_file():
        import tune
        sections.append(tune.summary(json.loads(local.read_text('ascii'))))
    for turn in range(ROUNDS):
        path=root/f'exchange-{turn}'/'exchange.json'
        if path.is_file():
            r=json.loads(path.read_text('ascii'))
            m=r['ce']
            sections.append(f"Shared v{r['base']} -> v{r['applied']}   lag {r['lag']}   "
                            f"weight {r['weight']:.3f}   CE {m['before']:.5f} -> {m['after']:.5f}")
    for n in STEPS:
        path=root/str(n)/'profile.txt'
        if path.exists():
            sections.append(f"{n} steps: {path.read_text('ascii')}")
    sections.append(summary(root))
    return '\n'.join(filter(None,sections))
