"""Run one common BF16 task in a fresh process, with isolated client state."""
import os, sys, json, time, subprocess, shutil, tempfile, signal
from pathlib import Path
from protocol import ROOT, RUN, STEPS, sha
from study import check_event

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
    print(f"Stopped at {event['steps']}/{event['n']} microsteps ({reason}). Sending limited diagnostics.",flush=True)
    return False

def complete(out, n):
    try:
        result=json.loads((out/'result.json').read_text('utf-8'))
        return (result['run']==RUN and result['n']==n and result['status']=='ok'
                and (out/'packet.gz').stat().st_size==result['packet_bytes']
                and sha(out/'packet.gz')==result['gzip_sha256'])
    except (OSError,ValueError,TypeError,KeyError):
        return False

def invoke(python, cache, out, scratch, n, check=None, extra=None):
    if n not in STEPS:
        raise ValueError('Unknown measurement')
    if complete(out,n):
        print(f'{n} steps already saved, skipping.',flush=True)
        return
    out.mkdir(exist_ok=True,parents=True)
    scratch.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=scratch,ignore_cleanup_errors=True) as temp:
        wd=Path(temp)
        app=wd/'app'
        shutil.copytree(ROOT/'src',app)
        shutil.copyfile(scratch.parent/'windows.bin', app/'windows.bin')
        for script in ('protocol.py','sketch.py','study.py'):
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
            TORCHINDUCTOR_COMPILE_THREADS='1',RAYON_NUM_THREADS='8',CUDA_VISIBLE_DEVICES='0',HIP_VISIBLE_DEVICES='0')
        if extra:
            env.update(extra)
        if check:
            check()
        print(f'Running {n} microsteps. Compiling can take several minutes.',flush=True)
        t0=time.monotonic()
        limit=1800 if n==24 else 10800
        with (out/'run.log').open('wb') as log:
            p=subprocess.Popen([str(python),'-B','-X','utf8','offline_test.py','auto-bf16',str(cache),str(wd),str(n)],
                cwd=app,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
            try:
                progress=0
                while p.poll() is None:
                    if check:
                        check()
                    elapsed=time.monotonic()-t0
                    if elapsed>limit:
                        return stopped(out,wd,'time_limit',elapsed)
                    if elapsed>=progress:
                        with (out/'run.log').open('rb') as f:
                            f.seek(max(0,os.fstat(f.fileno()).st_size-4096))
                            lines=f.read().decode('utf-8',errors='replace').splitlines()
                        display=[s for s in lines if s.startswith(('Microstep','Encoding','Compiling','GPU ','Plan ','Window '))]
                        print(f'  {int(elapsed)//60:02d}:{int(elapsed)%60:02d}  ',
                            display[-1] if display else 'Loading / compiling...',flush=True)
                        progress=elapsed+12
                    time.sleep(2)
            finally:
                if p.poll() is None:
                    if os.name=='nt':
                        p.kill()
                    else:
                        os.killpg(p.pid,signal.SIGKILL)
                    p.wait()
        if p.returncode or not (wd/'result.json').is_file():
            return stopped(out,wd,'runtime_exit',time.monotonic()-t0)
        result=json.loads((wd/'result.json').read_text('utf-8'))
        if result['status']!='ok':
            return stopped(out,wd,result['status'],time.monotonic()-t0)
        packet=wd/'local.gz'
        if packet.stat().st_size!=result['packet_bytes'] or result['n']!=n or result['run']!=RUN:
            raise RuntimeError('Incomplete update.')
        result['gzip_sha256']=sha(packet)
        shutil.copyfile(packet,out/'packet.tmp')
        if sha(out/'packet.tmp')!=result['gzip_sha256']:
            raise RuntimeError('Disk write error.')
        (out/'packet.tmp').replace(out/'packet.gz')
        (out/'result.tmp').write_text(json.dumps(result,allow_nan=False),'utf-8')
        (out/'result.tmp').replace(out/'result.json')
        print(f'Saved {n} steps. {round(65536*(n//8-1)/sum(result["seconds"][1:])):,} tok/s after warm-up.',flush=True)
