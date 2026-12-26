"""Local-only comparisons. Never put driver telemetry or device keys in a submission."""
import json
import math
import secrets
import shutil
import statistics

from placement_test import candidate, GUARD
from profiles import COMPARE
from protocol import RELEASE, LEGACY_RELEASE, REV


def assess(control, row, live=False):
    """Compare equal amounts of work on the same board after one warm-up window."""
    if row.get('status')!='ok':
        return row.get('status','failed')
    fields=['gpu','backend','kernel','precision','attention','torch','bits','fla','capacity_mib',
            'triton','steps','input_sha256','pair']
    if not live:
        fields+=['serial','head','ckpt','compiled','offload','loss_ckpt']
    if any(control.get(k)!=row.get(k) for k in fields) or not row.get('pair'):
        return 'different device, runtime or settings'
    if row['steps']!=COMPARE or row['precision']!='bf16':
        return 'unexpected workload'
    if (len(row['window_s'])!=3 or len(row['window_ce'])!=3 or
            not all(math.isfinite(x) and x>0 for x in row['window_s']+row['window_ce']) or
            not math.isfinite(row['tok_s']) or row['tok_s']<=0):
        return 'invalid readings'
    if any(abs(a-b)>.02 for a,b in zip(control['window_ce'],row['window_ce'])):
        return 'next-token loss drift'
    return 'matched'


def faster(control, row):
    return (row['peak_mib']+GUARD <= row['budget_mib'] and
            row['tok_s']>=1.03*control['tok_s'] and
            statistics.median(row['window_s']) < statistics.median(control['window_s']))


def summary(report):
    rows=report['runs']
    lines=['Local comparison · 32 microsteps each, last 24 timed']
    for label,row in rows.items():
        if row.get('status')!='ok':
            lines.append(f"{label}: {row.get('status','failed')}")
            continue
        change=row.get('change_pct')
        diff=f" ({change:+.1f}%)" if change is not None else ''
        execution='serial' if row['serial'] else 'parallel'
        compile_mode='compiled' if row['compiled'] else 'eager'
        lines.append(f"{label} · {row['gpu']} {row['kernel'].upper()} {execution} {compile_mode}: {row['tok_s']:,.0f} tok/s{diff}, "
                     f"{row['peak_mib']/1024:.2f} GiB reserved, {row['resident']}/20 blocks, "
                     f"{row['ckpt']}/28 checkpointed, tile {row['chunk']}, CE {row['ce']:.4f}, {row['check']}")
        d=row.get('diagnostics',{})
        readings=[f'{name} {d[key]:g}{unit}' for key,name,unit in (
            ('h2d_gb_s','host to GPU',' GB/s'),('d2h_gb_s','GPU to host',' GB/s'),
            ('link_gen','PCIe Gen',''),('link_width','lanes',''),
            ('gpu_pct','GPU busy','%'),('clock_mhz','clock',' MHz'),('power_w','power',' W'),
            ('limit_w','limit',' W'),('temp_c','temperature',' C'),
            ('power_cap_pct','power-capped samples','%'),('thermal_pct','thermal-limited samples','%')) if key in d]
        lines.append('  '+(' · '.join(readings) or 'Driver counters unavailable'))
    lines.append(report.get('decision','Incomplete comparison.'))
    return '\n'.join(lines)


def compare(root, launch, case='auto-bf16', *, live=False):
    """Use a fresh worker and the exact same initial state for every attempt."""
    key=secrets.token_hex(32)
    rows={}
    report=dict(schema=1,model=REV,client=LEGACY_RELEASE if live else RELEASE,
                live_client=RELEASE if live else None,runs=rows)
    root.mkdir(exist_ok=True,parents=True)
    def finish(message, spec=None):
        report['decision']=message
        path=root/'comparison.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False),'ascii')
        tmp.replace(path)
        print('\n'+summary(report)+'\nLocal report: '+str(path),flush=True)
        return spec
    def run(label, spec, profile):
        print(f'\n{label} | fixed BF16 input and optimizer',flush=True)
        result=launch(root/label,COMPARE,profile,tuning=spec,extra={'SENECA_PAIR_KEY':key})
        # The ephemeral board match and random key never enter the saved report.
        row=rows[label]={k:v for k,v in result.items() if k!='pair'}
        check=assess(baseline if label!='baseline' else result,result,label=='client-4.55-planner')
        if (label=='client-4.55-fixed' and check=='matched' and
                any(baseline.get(k)!=result.get(k) for k in ('block_ids','resident','chunk'))):
            check='client chose a different placement'
        row['check']=check
        if result.get('status')=='ok' and label.startswith('client-'):
            row['implementation']=RELEASE
        if check=='matched' and label!='baseline':
            row['change_pct']=round(100*(result['tok_s']/baseline['tok_s']-1),2)
        return result,check

    baseline,check=run('baseline',dict(mode='legacy' if live else 'baseline'),case)
    if check!='matched':
        return finish('Baseline unavailable. Keeping the original profile.')
    profile=baseline['placement_case']
    if live:
        _, fixed=run('client-4.55-fixed',dict(mode='live',compiled=baseline['compiled']),profile)
        _, native=run('client-4.55-planner',dict(mode='native'),profile)
        count=(fixed=='matched')+(native=='matched')
        return finish(f'{count}/2 local comparisons matched the baseline workload. No live task was requested.')
    best=baseline
    winner=None
    spec=candidate(baseline)
    for i in range(2):
        if not spec:
            break
        label='placement-'+str(i+1)
        result,check=run(label,spec,profile)
        if check!='matched':
            break
        if result['peak_mib']+GUARD>result['budget_mib']:
            rows[label]['check']='insufficient memory margin'
            break
        if faster(baseline,result) and result['tok_s']>best['tok_s']:
            best=result
            winner=dict(plan={**spec,'required_mib':max(spec['required_mib'],result['peak_mib']+GUARD)},
                        extra={'SENECA_PAIR_KEY':key,'SENECA_EXPECT_PAIR':baseline['pair']},label=label)
        spec=candidate(result,spec)
    if winner:
        return finish('Selected '+winner['label']+' for this comparison.',winner)
    reason='No safe improvement measured.' if len(rows)>1 else 'No larger safe plan available.'
    return finish(reason+' Keeping the original profile.')


def standalone(app, live):
    print('Local GPU test. Close CrowdGPT and games. No enrollment or result upload.')
    print('Up to 3 runs of 32 microsteps, up to 30 minutes per run. Model and data up to 2.1 GB.')
    print('Driver readings and transfer speeds stay on this computer.')
    if input('Start now? [y/N] ').strip().lower() not in ('y','yes'):
        return
    exe=app.choose(app.WORK)
    if not exe:
        return
    if shutil.disk_usage(app.WORK).free<6*2**30:
        raise RuntimeError('Free 6 GiB on the SENECA cache drive first.')
    app.prepare_windows(exe)
    app.verify_windows(app.WORK/'windows.bin')
    model=app.checkpoint()
    app.verify(model)
    root=app.WORK/('live-4.7' if live else 'memory-4.7')
    def launch(dest,n,case,**kwargs):
        return app.invoke(exe,model,dest,app.WORK/'cache',n,case=case,**kwargs)
    compare(root,launch,live=live)
