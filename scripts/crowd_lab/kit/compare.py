"""Independent, local before/after study. Never consume a Beta 4 submission."""
import hashlib
import json
import math
from pathlib import Path
import secrets
import shutil
import tempfile
import time

import setup_env
from profiles import COMPARE
from protocol import REV, RELEASE, DATA
from study import PLAN

WINDOW = PLAN['accumulation']
TOKENS = PLAN['context'] * PLAN['batch'] * WINDOW
PLACEMENT = ('serial', 'resident', 'head', 'ckpt', 'chunk', 'loss_ckpt', 'attention', 'offload')
LABELS = {'before':'Current Torch', 'control':'Updated Torch', 'after':'Updated FLA'}
SHARE = ('gpu','backend','platform','kernel','precision','torch','bits','triton','fla',
         'capacity_mib','peak_mib','budget_mib','window_s','tok_s','ce','compile_s','warmup_s',
         'compiled',*PLACEMENT)


def offer_return(app, report):
    rows = report['runs']
    if 'after' not in rows or not report.get('comparisons'):
        raise RuntimeError('No completed local comparison to send.')
    print('\nOptional private report to seneca-lm.net for performance analysis.')
    print('Includes GPU model, OS family, packages, memory and compiler settings,')
    print('timings, peak VRAM and loss. No device ID, logs, weights or public listing.')
    print('Server uses a keyed network hash to limit submissions. See the Lab sharing notice.')
    try:
        answer = input('Type SEND to contribute privately, or press Enter to keep local: ')
    except EOFError:
        answer = ''
    if answer.strip().upper()!='SEND':
        print('Kept local.')
        return
    # Never serialize the raw report or accept a destination from a saved file.
    payload = dict(protocol='compare-4.5-v1',mode=report['mode'],model=report['model'],
                   dataset=report['dataset'],client=report['client'],sample=rows['before']['input_sha256'],
                   runs={k:{field:r[field] for field in SHARE} for k,r in rows.items()
                         if k in LABELS})
    try:
        reply = app.call('compare',data=json.dumps(payload,allow_nan=False).encode('ascii'),
                         extra={'Content-Type':'application/json','X-Seneca-Consent':'private-compare-v1'})
        if reply.get('comparison')!='private-compare-v1':
            raise RuntimeError('No confirmation')
    except (OSError,ValueError,RuntimeError) as exc:
        raise RuntimeError('No receipt. Your result is saved. Retry with --send-comparison.') from exc
    print('Private comparison received. Thank you.')


def available(work):
    """Prefer the actual CrowdGPT install over a previously created Lab runtime."""
    options = list(dict.fromkeys(setup_env.candidates(work)))
    options.sort(key=lambda py: (not any(p.lower()=='crowdgpt' for p in py.parts), work in py.parents))
    baseline = ready = None
    for py in options:
        if not py.is_file():
            continue
        state, detail = setup_env.probe(py, work=work)
        if state not in ('torch','ready'):
            continue
        if not baseline:
            baseline = py
            print('Current setup:', detail)
        if state == 'ready':
            ready = py
            break
    return baseline, ready


def validate(row, case, expected):
    if row.get('status') != 'ok':
        raise RuntimeError(f"{case} stopped ({row.get('status','unknown')}). No speedup calculated.")
    if (row['precision']!='bf16' or row['kernel']!=case.split('-')[0] or
            row['steps']!=COMPARE or row['input_sha256']!=expected or not row.get('pair')):
        raise RuntimeError('Workload or kernel changed. No speedup calculated.')
    if (len(row['window_s'])!=COMPARE//WINDOW-1 or
            not all(math.isfinite(s) and s>0 for s in row['window_s']) or
            not math.isfinite(row['ce']) or not math.isclose(
                row['tok_s'], TOKENS*len(row['window_s'])/sum(row['window_s']), abs_tol=.01)):
        raise RuntimeError('Invalid timing or loss. No speedup calculated.')


def compare(a, b):
    # Hardware identities are compared inside measure() and discarded immediately.
    changed = [k for k in (*PLACEMENT,'compiled','torch','bits','triton','fla') if a[k]!=b[k]]
    ratio = b['tok_s']/a['tok_s']
    return dict(ratio=round(ratio,5), percent=round(100*(ratio-1),2), changed=changed,
                same_plan=not any(k in changed for k in PLACEMENT),
                ce_difference=round(b['ce']-a['ce'],6))


def summary(report):
    rows = report['runs']
    lines = ['SENECA | BF16 | 4096 tokens | 8 warm-up + 24 timed microsteps']
    if 'before' not in rows:
        return 'No completed baseline.'
    a = rows['before']
    lines.append(f"{a['gpu']} | {a['backend']} | {a['platform']} | {report['mode']}")
    for key in LABELS:
        if key not in rows:
            continue
        r = rows[key]
        title = 'FLA' if report['mode']=='kernel-only' and key=='after' else LABELS[key]
        lines.append(f"{title:14} {r['tok_s']:,.0f} tok/s | {r['peak_mib']/1024:.2f} GiB | "
                     f"CE {r['ce']:.4f} | compile {r['compile_s']:.1f}s | warm-up {r['warmup_s']:.1f}s")
        lines.append(f"  PyTorch {r['torch']} | Triton {r['triton']} | FLA {r['fla']} | "
                     f"{'compiled' if r['compiled'] else 'eager'}")
    if 'setup_s' in report:
        lines.append(f"Optional package setup and GPU check: {report['setup_s']:.1f}s")
    if 'after' not in rows:
        lines.append('Incomplete. No speedup calculated.')
        return '\n'.join(lines)
    for name, result in report['comparisons'].items():
        lines.append(f"{name}: {result['ratio']:.2f}x ({result['percent']:+.1f}%)")
        if result['changed']:
            lines.append('  Changed: '+', '.join(result['changed']))
        if not result['same_plan']:
            lines.append('  Memory or attention plan changed. Compare complete setups only.')
    lines.append('Timings exclude setup, compilation and the first optimizer window.')
    return '\n'.join(lines)


def results(work):
    path = work/'compare-4.5'/'latest.json'
    return summary(json.loads(path.read_text('ascii'))) if path.is_file() else ''


def run(app):
    work = app.WORK
    print('SENECA | Local Triton + FLA comparison. Close other GPU apps first.')
    print('Same GPU, BF16 checkpoint and batches. Two or three runs of up to 15 min each.')
    print('Downloads up to 2.1 GB of verified model and data if needed. No study enrollment.')
    print('Package setup and sending your result each need separate approval.')
    if input('Run this comparison? [y/N] ').strip().lower() not in ('y','yes'):
        return
    if shutil.disk_usage(work).free < 6*2**30:
        raise RuntimeError('Free at least 6 GiB on the SENECA cache drive first.')
    original, ready = available(work)
    if not original:
        mode = 'fresh-install'
        print('No working GPU Torch found. A new isolated setup will pause before adding FLA.')
        print('Linux PyTorch already includes Triton. Windows adds Triton after the baseline.')
    elif original==ready:
        mode = 'kernel-only'
        print('FLA already available. Comparing Torch and FLA in this runtime. No installation.')
    else:
        mode = 'existing-runtime' if ready else 'isolated-install'
        print('Measuring the current Torch environment first.')
    root = work/'compare-4.5'
    root.mkdir(exist_ok=True,mode=0o700)
    folder = Path(tempfile.mkdtemp(prefix='run-', dir=root))
    report = dict(schema=1, mode=mode, model=REV, dataset=DATA, client=RELEASE,
                  context=PLAN['context'], batch=PLAN['batch'], accumulation=WINDOW,
                  warmup_steps=WINDOW, measured_tokens=(COMPARE//WINDOW-1)*TOKENS, runs={})
    rows = report['runs']
    pair_key = secrets.token_hex(32)
    identity = model = expected = None
    setup_start = None

    def save():
        text = json.dumps(report,indent=2,allow_nan=False)
        (folder/'comparison.json').write_text(text,'ascii')
        marker = root/'latest.tmp'
        marker.write_text(text,'ascii')
        marker.replace(root/'latest.json')

    def measure(label, py):
        nonlocal model, identity, expected
        if model is None:
            app.prepare_windows(py)
            app.verify_windows(work/'windows.bin')
            model = app.checkpoint()
            app.verify(model)
            sample = (work/'windows.bin').read_bytes()[:COMPARE*PLAN['batch']*(PLAN['context']+1)*2]
            expected = hashlib.sha256(sample).hexdigest()
        case = 'fla-tuned' if label=='after' else 'torch-tuned'
        print('\n'+('FLA' if label=='after' else LABELS[label]),flush=True)
        started = time.monotonic()
        row = app.invoke(py,model,folder/label,work/'cache',COMPARE,case=case,
                         extra={'SENECA_PAIR_KEY':pair_key})
        validate(row,case,expected)
        signature = (row.pop('pair'), row['backend'], row['gpu'], row['capacity_mib'])
        if identity is not None and identity != signature:
            raise RuntimeError('Physical GPU changed. No speedup calculated.')
        identity = signature
        row['elapsed_s'] = round(time.monotonic()-started,3)
        rows[label] = row
        if label!='after':
            save()
        print(f"{row['tok_s']:,.0f} tok/s after warm-up", flush=True)

    def staged(py):
        nonlocal setup_start
        measure('before',py)
        setup_start = time.monotonic()

    def approve(fallback, minimum):
        nonlocal setup_start
        print('Download several GB from PyTorch and PyPI into a separate SENECA environment?')
        print(f'Allow {minimum} GiB free. Your CrowdGPT installation stays unchanged.')
        if input('Install the benchmark packages? [y/N] ').strip().lower() not in ('y','yes'):
            return False
        setup_start = time.monotonic()
        return True

    try:
        if original:
            measure('before',original)
        if not ready:
            ready = setup_env.offer_setup(work, bool(original), install=approve,
                                          before=staged if not original else None)
            if not ready:
                print('Setup declined. No speedup calculated.')
                return
            report['setup_s'] = round(time.monotonic()-setup_start,3)
        if mode!='kernel-only':
            measure('control',ready)
        measure('after',ready)
        a,b = rows['before'],rows['after']
        report['comparisons'] = {}
        if mode!='kernel-only':
            report['comparisons']['Full setup vs baseline'] = compare(a,b)
            report['comparisons']['Torch after vs before'] = compare(a,rows['control'])
        report['comparisons']['FLA vs Torch in same runtime'] = compare(rows.get('control',a),b)
        save()
    finally:
        if rows:
            print('\n'+summary(report))
            print('Local report:',folder/'comparison.json')
    offer_return(app,report)
