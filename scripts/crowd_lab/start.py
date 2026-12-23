"""SENECA voluntary, bounded Crowd-v1.7 GPU study. No production tasks."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'kit'))
sys.path.insert(0,str(BASE))
from protocol import DATA, FILES, INPUT, REV, RUN, STEPS, check_kit, verify, verify_windows, sha
from session import complete,invoke
from transfer import call, package, reserve, upload
from study import PLAN
from live_view import summary
from profiles import LAB
from benchmark import run, results

WIN=os.name=='nt'
WORK=(Path(os.environ['LOCALAPPDATA'])/'SenecaF17' if WIN else Path.home()/'.cache/seneca-falcon-v1')
FOLDER=WORK/RUN/'beta4'
SLICE='9d52d2134c9a1df87d7a65c2ed305a4c3ff0480b4b992b56b2ab39ac73e733de'
DATA_URL=f'https://huggingface.co/datasets/CrowdGPT/CrowdGPT-v2-600B/resolve/{DATA}/chunks/chunk_0072.bin'

PROBE="""
import sys,importlib.util as u,importlib.metadata as m
need=[k for k in ('numpy','torch','bitsandbytes','psutil','requests','safetensors','rich','einops','transformers') if not u.find_spec(k)]
if need:sys.exit('missing '+', '.join(need))
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):sys.exit('No native BF16 GPU')
if not (torch.version.hip or torch.version.cuda):sys.exit('CUDA or ROCm required')
print('GPU ready:',torch.cuda.get_device_name(0),round(torch.cuda.get_device_properties(0).total_memory/2**30,1),'GiB')
"""

def find_env():
    exe='Scripts/python.exe' if WIN else 'bin/python'
    home=Path.home()
    install=(Path(os.environ['LOCALAPPDATA'])/'CrowdGPT' if WIN else home/'.local/share/crowdgpt')
    paths=[WORK/'env'/exe,install/'.venv'/exe,home/'.venvs/crowdgpt'/exe,Path(sys.executable),Path(shutil.which('python') or '.')]
    reasons=[]
    for p in dict.fromkeys(paths):
        if not p.is_file():
            continue
        try:
            proc=subprocess.run([str(p),'-I','-B','-X','utf8','-c',PROBE],timeout=120,capture_output=True,
                env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='0',HIP_VISIBLE_DEVICES='0'))
            if proc.returncode==0:
                print(proc.stdout.decode('utf-8','replace').strip(),flush=True)
                return p
            reasons.append(proc.stderr.decode('utf-8','replace').strip().splitlines()[-1][:160] if proc.stderr else 'GPU probe failed')
        except (OSError,subprocess.TimeoutExpired):
            reasons.append('Python environment failed to start')
    raise RuntimeError('No matching GPU environment. '+ ' / '.join(dict.fromkeys(reasons))+
        '. Use a compatible CrowdGPT Full install. No packages were changed.')


def request(url,offset,last):
    req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{last}','User-Agent':'SENECA-Lab/1.0'})
    response=urllib.request.urlopen(req,timeout=90)
    if not (response.geturl().startswith('https://') and response.status==206
            and response.headers.get('Content-Range','').startswith(f'bytes {offset}-{last}/')):
        response.close()
        raise RuntimeError('Unexpected Hugging Face response. Check your connection.')
    return response


def prepare_windows(exe):
    path=WORK/'windows.bin'
    if path.is_file() and sha(path)==INPUT:
        return
    print('Getting the fixed 10 MiB sample from Hugging Face...',flush=True)
    with request(DATA_URL,314572800,325058559) as response:
        raw=response.read(10485761)
    if len(raw)!=10485760 or hashlib.sha256(raw).hexdigest()!=SLICE:
        raise RuntimeError('Sample content mismatch.')
    script="""import numpy as np,sys
data=sys.stdin.buffer.read()
ix=np.random.RandomState([30,0]).permutation(len(data)//8194)[:1200]
sys.stdout.buffer.write(b''.join(data[i*8194:(i+1)*8194] for i in ix))
"""
    buf=subprocess.check_output([str(exe),'-I','-B','-c',script],input=raw,timeout=60)
    if hashlib.sha256(buf).hexdigest()!=INPUT:
        raise RuntimeError('Unexpected sample order.')
    temp=path.with_suffix('.partial')
    temp.write_bytes(buf)
    temp.replace(path)


def checkpoint():
    candidates=[BASE/'_model',WORK/'model'/REV]
    for folder in (BASE.parent,BASE.parent.parent):
        candidates.extend(folder/name/'_model' for name in ('Falcon','SENECA-Falcon/Falcon','SENECA-Falcon',''))
    for path in dict.fromkeys(candidates):
        if all((path/f).is_file() and (path/f).stat().st_size==size for f,(size,_) in FILES.items()):
            if all(sha(path/f)==digest for f,(_,digest) in FILES.items()):
                print('Using verified model already on disk.',flush=True)
                return path
    cache=WORK/'model'/REV
    cache.mkdir(parents=True,exist_ok=True)
    for name,(size,digest) in FILES.items():
        dest=cache/name
        if dest.exists() and sha(dest)==digest:
            continue
        tmp=dest.with_suffix('.partial')
        start=tmp.stat().st_size if tmp.exists() and tmp.stat().st_size<size else 0
        with request(f'https://huggingface.co/CrowdGPT/Crowd-v1.7/resolve/{REV}/{name}',start,size-1) as src:
            with tmp.open('ab' if start else 'wb') as f:
                while buf:=src.read(4<<20):
                    if f.tell()+len(buf)>size:
                        raise RuntimeError('Unexpected model length.')
                    f.write(buf)
                    print(f'\r{name}  {100*f.tell()/size:.1f}%',end='',flush=True)
        print()
        if sha(tmp)!=digest:
            raise RuntimeError('Checkpoint incomplete or hash mismatch. Reopen START to retry.')
        tmp.replace(dest)
    return cache


@contextlib.contextmanager
def locked():
    with (FOLDER/'busy.lock').open('a+b') as handle:
        handle.seek(0)
        try:
            if WIN:
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError('Another SENECA test is running.') from None
        yield


def main():
    check_kit()
    if sys.argv[1:]==['--check']:
        print('Package verified. No GPU work, enrollment or uploads.')
        return
    if sys.argv[1:]==['--results']:
        print(results(FOLDER) or summary(WORK/RUN/'adaptive2') or 'No saved test results yet.')
        return
    if sys.argv[1:]:
        raise RuntimeError('Run START without options.')
    print('SENECA  |  Crowd-v1.7  |  GPU study   |   Beta 4\n')
    if (FOLDER/'received.txt').is_file():
        print('This study was already submitted. No new test or upload is needed.')
        print(results(FOLDER) or 'No saved measurements available.')
        return
    print('Close CrowdGPT and games. Keep this window open until the receipt appears.')
    print('1. Compare BF16 Torch, compatible FLA 0.6.2 and FP32. Test memory settings.')
    print('2. Train shared control weights with other testers in 3 short exchanges.')
    print('   Their clients can download the updated control weights. No raw reports are shared.')
    print('3. Compare 24 + 600 steps against the original R9700 reference.')
    print('Up to 15 min per probe or exchange, then 30 min + 3 h. Downloads up to 2.1 GB.')
    print('This sends completed test updates (~170 MB total), timings, losses, GPU family,')
    print('OS family and package versions to seneca-lm.net for private evaluation.')
    print('Includes VRAM capacity, memory plan and transfer timestamps. On failure it sends')
    print('a reason code, phase and step count. No personal files, device IDs or logs.')
    print('Unused slots and raw packets expire 7 days after joining. Summaries stay private.')
    print('This test is separate from community training.')
    print('Beta 4 starts a new test. Reopening it reuses saved stages and the original model.')
    if input('Participate and send those test results automatically? [y/N] ').strip().lower() not in ('y','yes'):
        print('Cancelled.')
        return
    if not WIN:
        os.umask(0o077)
    FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
    with locked():
        try:
            submit()
        finally:
            report=results(FOLDER)
            if report:
                print('\n'+report)


def submit():
    failed=FOLDER/'failure.json'
    ready=failed.is_file() or all(complete(FOLDER/str(n),n) for n in STEPS)
    if not ready:
        print('Checking your GPU and existing CrowdGPT install...',flush=True)
        exe=find_env()
        if shutil.disk_usage(WORK).free<6*2**30:
            raise RuntimeError('Please free 6 GiB on the system disk.')
    study=call('study')
    if study.get('assignment')!=PLAN or study.get('beta4')!=LAB:
        raise RuntimeError('Study assignment changed. Check the SENECA page for the current launcher.')
    ticket,reply=reserve(FOLDER)
    if reply['state'] in ('waiting','uploading'):
        if not ready:
            prepare_windows(exe)
            verify_windows(WORK/'windows.bin')
            data=checkpoint()
            verify(data)
            def launch(dest,n,case,relay=None):
                return invoke(exe,data,dest,WORK/'cache',n,case=case,relay=relay)
            run(FOLDER,ticket,launch)
        print('Packing verified updates...',flush=True)
        archive=package(FOLDER)
        reply=upload(ticket,archive)
    if reply['state']=='invalid':
        raise RuntimeError('Server validation failed. Please contact the study organizer.')
    (FOLDER/'received.txt').write_text(reply['sha256'][:12],encoding='ascii')
    print('\nSubmission received. Receipt',reply['sha256'][:12],'-',reply['state'])
    if failed.is_file():
        print('Incomplete test. Private diagnostic received. No files to send.')
    else:
        print('You are done. No need to send files or keep this open.')

if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped. Reopen START to retry the incomplete stage.')
        sys.exit(130)
    except Exception as exc:
        print('Stopped:',str(exc)[:360])
        print('Completed stages are saved. Reopen START to resume.')
        sys.exit(1)
