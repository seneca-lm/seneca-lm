"""Run one common BF16 task in a fresh process, with isolated client state."""
import os, sys, json, time, subprocess, shutil, tempfile, signal
from pathlib import Path
from protocol import ROOT, RUN, STEPS, RELEASE, sha
from study import check_event
from live_view import LiveView
from profiles import TRIAL, PROBES, COMPARE

def stopped(out,wd,reason,elapsed):
    source=wd/('result.json' if (wd/'result.json').is_file() else 'progress.json')
    if not source.is_file():
        raise RuntimeError(f'No hardware report. See {out/"run.log"}')
    event=json.loads(source.read_text('utf-8'))
    event.update(status=reason,elapsed_s=round(elapsed))
    check_event(event)
    dest=out.parent/'failure.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(event,allow_nan=False),encoding='ascii')
    tmp.replace(dest)
    print(f"Stopped at {event['steps']}/{event['n']} microsteps ({reason}).",flush=True)
    return False

def complete(out, n):
    try:
        result=json.loads((out/'result.json').read_text('utf-8'))
        return (result['run']==RUN and result.get('client')==RELEASE and result['n']==n and result['status']=='ok'
                and (out/'packet.gz').stat().st_size==result['packet_bytes']
                and sha(out/'packet.gz')==result['gzip_sha256'])
    except (OSError,ValueError,TypeError,KeyError):
        return False

def invoke(python, cache, out, scratch, n, check=None, extra=None, *, case='auto-bf16', relay=None, tuning=None):
    from setup_env import first_device
    from full_wire import LONG
    trial=n in (TRIAL,COMPARE) or relay is not None
    if tuning is not None:
        from placement_test import validate
        validate(tuning,n,case,pilot=relay is not None)
        if relay is not None and not all((extra or {}).get(k) for k in ('SENECA_PAIR_KEY','SENECA_EXPECT_PAIR')):
            raise ValueError('Missing Async device check')
    if n==COMPARE and ((tuning is None and case not in ('torch-tuned','fla-tuned')) or not (extra or {}).get('SENECA_PAIR_KEY')):
        raise ValueError('Missing local comparison settings')
    if n not in (*STEPS,TRIAL,COMPARE,8,LONG['steps']) or (n in (8,LONG['steps']))!=(relay is not None) or case not in (*PROBES,'auto-bf16'):
        raise ValueError('Unknown measurement')
    if not trial and complete(out,n):
        print(f'{n} steps already saved, skipping.',flush=True)
        return
    out.mkdir(exist_ok=True,parents=True)
    scratch.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=scratch,ignore_cleanup_errors=True) as temp:
        wd=Path(temp)
        app=wd/'app'
        # Protocol 2's short exchanges and the A/B control use frozen 4.49.
        legacy = n==8 or (tuning is not None and tuning['mode']=='legacy')
        shutil.copytree(ROOT/('reference449' if legacy else 'src'),app)
        if tuning is not None:
            (wd/'tuning.json').write_text(json.dumps(tuning,allow_nan=False),'ascii')
        shutil.copyfile(scratch.parent/'windows.bin', app/'windows.bin')
        for script in ('protocol.py','sketch.py','study.py','live_view.py','profiles.py','exchange_gpu.py','full_gpu.py','full_wire.py','placement_test.py','telemetry.py'):
            shutil.copyfile(ROOT/script,app/script)
        shutil.copyfile(ROOT/'worker.py',app/'offline_test.py')
        env={k:v for k,v in os.environ.items() if not k.upper().startswith(
            ('HF_','HUGGING','CROWDGPT','CROWD_','PYTHON','AWS_','SENECA','TORCHINDUCTOR_','TRITON_'))
            and not any(s in k.upper() for s in ('TOKEN','SECRET','PASSWORD','API_KEY'))}
        env.update(HOME=temp,USERPROFILE=temp,APPDATA=temp,LOCALAPPDATA=temp,XDG_CACHE_HOME=temp,
            XDG_DATA_HOME=temp,XDG_CONFIG_HOME=temp,TMPDIR=temp,TMP=temp,TEMP=temp,
            TORCHINDUCTOR_CACHE_DIR=str(scratch/'inductor'),TRITON_CACHE_DIR=str(scratch/'triton'),
            HF_HUB_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TRANSFORMERS_OFFLINE='1',
            HF_DATASETS_OFFLINE='1',CROWDGPT_NO_UPDATE='1',PYTHONNOUSERSITE='1',
            PYTHONUTF8='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',
            TORCHINDUCTOR_COMPILE_THREADS='1',RAYON_NUM_THREADS='8',**first_device())
        if os.environ.get('SENECA_DESKTOP')=='1' and 'SENECA_DESKTOP_CAP' in os.environ:
            env['SENECA_DESKTOP_CAP']=os.environ['SENECA_DESKTOP_CAP']
        if extra:
            env.update(extra)
        if check:
            check()
        label=case if trial else f'Reference {STEPS.index(n)+1}/{len(STEPS)}  |  {case}'
        if case=='torch-production':
            label='Torch FP32  |  CrowdGPT 4.55 profile'
        print(f'\n{label}  |  {n} microsteps. First-time compilation may take several minutes.',flush=True)
        if relay:
            relay.prepare(wd)
        print('Live VRAM is reserved by PyTorch. Loss is next-token CE.',flush=True)
        print('ETA excludes setup and transfers. Probe estimates cover this probe only.',flush=True)
        view=LiveView(n)
        t0=time.monotonic()
        limit=1800 if tuning is not None and n==COMPARE else 900 if trial else 1800 if n==24 else 10800
        def abort(reason):
            if not trial:
                return stopped(out,wd,reason,time.monotonic()-t0)
            source=wd/'progress.json'
            record=json.loads(source.read_text('ascii')) if source.exists() else {}
            return dict(**record,status=reason)
        with (out/'run.log').open('wb') as log:
            own_group=os.name!='nt' and os.environ.get('SENECA_DESKTOP')!='1'
            p=subprocess.Popen([str(python),'-B','-X','utf8','offline_test.py',case,str(cache),str(wd),str(n)],
                cwd=app,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=own_group)
            try:
                next_check=0
                while p.poll() is None:
                    elapsed=time.monotonic()-t0
                    if check and elapsed>=next_check:
                        check()
                        next_check=elapsed+2
                    if elapsed>limit:
                        view.clear()
                        return abort('time_limit')
                    if relay:
                        relay.pump(wd)
                    view.refresh(out/'run.log',elapsed)
                    time.sleep(1)
                view.refresh(out/'run.log',time.monotonic()-t0,final=True)
            finally:
                if p.poll() is None:
                    if not own_group:
                        p.kill()
                    else:
                        os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
                view.clear()
        if p.returncode or not (wd/'result.json').is_file():
            return abort('runtime_exit')
        result=json.loads((wd/'result.json').read_text('utf-8'))
        if trial:
            if relay:
                relay.pump(wd)
            if (wd/'journal.bin').is_file() and result['status']=='ok':
                (wd/'journal.bin').replace(out/'packet.bin')
            return result
        if result['status']!='ok':
            return stopped(out,wd,result['status'],time.monotonic()-t0)
        packet=wd/'local.gz'
        if (packet.stat().st_size!=result['packet_bytes'] or result['n']!=n or result['run']!=RUN
                or result.get('client')!=RELEASE):
            raise RuntimeError('Incomplete update.')
        result['gzip_sha256']=sha(packet)
        shutil.copyfile(packet,out/'packet.tmp')
        if sha(out/'packet.tmp')!=result['gzip_sha256']:
            raise RuntimeError('Disk write error.')
        (out/'packet.tmp').replace(out/'packet.gz')
        (out/'result.tmp').write_text(json.dumps(result,allow_nan=False),'utf-8')
        (out/'result.tmp').replace(out/'result.json')
        print(f'Saved {n} steps. {round(65536*(n//8-1)/sum(result["seconds"][1:])):,} tok/s after warm-up.',flush=True)
