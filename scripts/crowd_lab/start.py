"""SENECA voluntary, bounded Crowd-v1.7 GPU study. No production tasks."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'kit'))
sys.path.insert(0,str(BASE))
from protocol import DATA, FILES, INPUT, REV, RUN, STEPS, check_kit, verify, verify_windows, sha
from session import complete,invoke
from transfer import call, package, reserve, upload, limit_label
from study import PLAN
from live_view import summary
from profiles import LAB
from benchmark import run, results
from setup_env import choose

WIN=os.name=='nt'
WORK=(Path(os.environ['LOCALAPPDATA'])/'SenecaF17' if WIN else Path.home()/'.cache/seneca-falcon-v1')
def shared_folder():
    # Keep one GPU lock and the existing Async tickets across launcher upgrades.
    return WORK/RUN/'beta4'


from lab_attention import requested
FOLDER=shared_folder()/('trainer-4.60-cudnn' if requested() else 'trainer-4.60')
SLICE='9d52d2134c9a1df87d7a65c2ed305a4c3ff0480b4b992b56b2ab39ac73e733de'
DATA_URL=f'https://huggingface.co/datasets/CrowdGPT/CrowdGPT-v2-600B/resolve/{DATA}/chunks/chunk_0072.bin'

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
    buf=subprocess.check_output([str(exe),'-I','-B','-c',script],input=raw,timeout=60,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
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
    shared_folder().mkdir(mode=0o700,parents=True,exist_ok=True)
    with (shared_folder()/'busy.lock').open('a+b') as handle:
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


def ask_public():
    print('\nOptional public GPU comparison on seneca-lm.net')
    print('Only if both checks pass, list the GPU model, OS family, backend, kernel,')
    print('memory and compilation settings, speed, VRAM, loss and agreement scores.')
    print('Anyone can download and keep this summary. Raw reports stay private.')
    print('Enter keeps the run private. On resume the choice at final upload applies.')
    return input('Type PUBLIC to publish if both checks pass, or press Enter for private: ').strip().upper() == 'PUBLIC'


def study_folder(repeat):
    """Keep receipts, tickets and calibration separate. Caller holds the common lock."""
    if not repeat or not (FOLDER/'received.txt').is_file():
        return FOLDER
    seq = 1
    while True:
        folder = FOLDER/f'repeat-{seq:04d}'
        if folder.is_symlink():
            raise RuntimeError('Unexpected study folder.')
        if not (folder/'received.txt').is_file():
            folder.mkdir(mode=0o700,exist_ok=True)
            return folder
        seq += 1


def async_status(name, **d):
    if name=='session':
        if not d.get('case'):
            print(f"Async | Session {d['session']}",flush=True)
        else:
            print(f"Block {d['steps']+1}/{d['total']} | {d['case']}",flush=True)
            if d.get('eta'):
                print(f"Estimated compute time left this session ~{(d['eta']+59)//60} min (excludes transfers).",flush=True)
    elif name=='verification':
        if 'matched' in d or 'disputed' in d:
            print(f"Peer reviews | {d.get('matched',0)} matched, {d.get('disputed',0)} referred to the Lab.")
        print(f"Checked so far | {d['accepted']} passed, {d['pending']} pending, "
              f"{d['rejected']} mismatched, {d['failed']} incomplete.",flush=True)
    elif name=='finishing':
        print('Stop requested. Any active block will finish uploading.',flush=True)
    elif name=='paused':
        print('Stopped at a block boundary. Reopen Async to continue.',flush=True)
    elif name=='enrollment_limit':
        print(limit_label(d.get('phase')),flush=True)
        if d.get('eta'):
            print(f"Check again in {(d['eta']+59)//60} min.",flush=True)
        print('Previous uploads are saved.',flush=True)
    elif name=='stage' and d.get('phase')=='host_adam':
        print('Async | Update outside the numeric limit. Retrying this block once with FP32 Adam in system RAM.',flush=True)
    elif name=='stage' and d.get('phase')=='host_saved':
        print('Async | Reusing FP32 Adam in system RAM. Training precision is unchanged.',flush=True)
    elif name=='stage' and d.get('phase') in ('tuned','fallback'):
        print('Async | '+('Tuned memory plan' if d['phase']=='tuned' else 'Retry on original plan'),flush=True)
    elif name=='peer_role':
        print('Peer check | Recomputing a block independently.' if d['phase']=='reviewer' else
              'New update | Another participant or the Lab will check this block.',flush=True)
    elif name=='review_ended':
        print('This review expired or was reassigned. Moving on without uploading it.',flush=True)
    elif name=='submitted':
        print(f"Sent {d['steps']}/{d['total']} blocks. Verification runs separately.")
    elif name=='result':
        print(f"{d['case']}  {d['speed']:,.0f} tok/s  {d['reserved']:.2f} GiB  CE {d['loss']:.4f}")
    elif name=='full_checks':
        if 'matched' in d or 'disputed' in d:
            print(f"Peer reviews | {d.get('matched',0)} matched, {d.get('disputed',0)} referred to the Lab.")
        print(f"Verified {d['accepted']}, pending {d['pending']}, rejected {d['rejected']}, failed {d['failed']}.")
        if d['pending']:
            print('You can close this window. Run ASYNC-RESULTS.cmd or bash start.sh --async-results later.')
    elif name=='checks_unavailable':
        print('No receipt available. Check the connection or run Async first.')
    elif name=='upload':
        if d.get('eta'):
            print(f"Upload interrupted. Checking saved progress in {d['eta']} seconds...",flush=True)
        else:
            print('Uploading the compressed update...')
    elif name=='transfer' and d.get('phase')=='updates':
        print(f"\rAsync updates {d['index']}/{d['count']}  {d['received']/1e6:.0f}/{d['size']/1e6:.0f} MB"
              f"  {d['bps']/1e6:.2f} MB/s    ", end='\n' if d['received']==d['size'] else '', flush=True)
    elif name=='download':
        print('Checking model files and downloading verified updates as needed...',flush=True)


def async_test(receipt, *, peer=False, target='auto'):
    import desktop
    import async_run
    repeat=False
    mode='pilot_receipt' if receipt else 'pilot'
    if not WIN:
        os.umask(0o077)
    if not receipt:
        from full_client import available
        if peer:
            available(peer=True)
            print('Peer checks | Share backend, memory tier and BF16 or FP32 profile with SENECA.')
            print('Share rounded tokens/s and step progress to match reviewers. Only one update counts.')
            print('Checks use the same starting weights and sample. Your upload stays private until accepted.')
        else:
            available()
        print('SENECA Async | 3 x 40 microsteps. Close CrowdGPT first.')
        print('Device',target,'| Auto uses native GPU BF16 when available, otherwise GPU Torch FP32.')
        print('FP32 is experimental. Allow up to 3 hours per block on slow devices.')
        if target=='cpu':
            print('CPU training uses system RAM and can be very slow. No GPU work.')
        print('Send your training profile and three compressed updates to SENECA for independent verification.')
        print('Participants can download accepted updates and derived checkpoints. No public GPU listing.')
        print('Verified files may download from a private Hugging Face mirror. Local cache up to 4 GiB.')
        print('Allow 14 GiB free after setup, up to 2.1 GB initial download, then up to 11.3 GB')
        print('of verified history per run and 340 MB upload. Setup may need additional space.')
        print('REPEAT requests another session after each set of 3 uploads. Transfer limits apply')
        print('per session. Up to 20 Async sessions per public IP in a rolling 24 hours.')
        choice=input('Share updates? Y for one session, REPEAT until stopped or limited, Enter to cancel: ').strip().lower()
        if choice not in ('y','yes','repeat'):
            return
        repeat=choice=='repeat'
        print('FP32 uses one Torch profile and skips local comparisons in all modes.')
        print('[Q]     Quick     Reuse a profile or time compatible kernels, 16 steps each.')
        print('[D]     Direct    Skip all benchmarks and start the first block.')
        print('[O]     Optimize  Compare profiles and run up to 3 extra local memory tests')
        print('                  of 32 microsteps each (up to 30 minutes each).')
        saved=async_run.preference(WORK)
        label={'pilot':'Quick','pilot_direct':'Direct','pilot_optimize':'Optimize'}[saved]
        modes={'':saved,'q':'pilot','quick':'pilot','d':'pilot_direct','direct':'pilot_direct',
               'o':'pilot_optimize','optimize':'pilot_optimize'}
        while True:
            answer=input(f'Choose Q, D or O. Enter selects {label}. Only this choice is remembered: ').strip().lower()
            if answer in modes:
                mode=modes[answer]
                break
    desktop.execute(sys.modules[__name__],mode,None,lambda:None,async_status,repeat=repeat,
                    target=None if receipt else target, peer=peer)
    if not receipt:
        print('Check the latest receipt with ASYNC-RESULTS.cmd or bash start.sh --async-results.')


def spk3_check():
    """Make one real update for an offline comparison with another GPU."""
    print('Local 4.60 SPK3 check. 24 BF16/FLA microsteps, no enrollment or uploads.')
    print('Close games and CrowdGPT. Missing model or sample files will be downloaded.')
    print('The ZIP contains measurements and the compressed model update. Share it privately.')
    if input('Run this check? [y/N] ').strip().lower() not in ('y','yes'):
        return
    with locked():
        exe=choose(WORK)
        if not exe:
            return
        if shutil.disk_usage(WORK).free<6*2**30:
            raise RuntimeError('Please free 6 GiB on the system disk.')
        prepare_windows(exe)
        verify_windows(WORK/'windows.bin')
        data=checkpoint()
        verify(data)
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            root=Path(tmp)
            if invoke(exe,data,root/'24',WORK/'cache',24,case='fla-tuned') is False:
                raise RuntimeError('No update saved. This check needs BF16, Triton and FLA 0.6.2.')
            archive=package(root,local_check=True)
            dest=Path(tempfile.mkdtemp(prefix='SPK3-',dir=BASE))/archive.name
            shutil.copyfile(archive,dest)
            if sha(dest)!=sha(archive):
                raise RuntimeError('Copy failed. Discard the incomplete ZIP.')
            print('Local update saved to',dest)


def main():
    check_kit()
    if sys.argv[1:]==['--spk3-check']:
        spk3_check()
        return
    if sys.argv[1:2]==['--desktop']:
        import desktop
        desktop.main(sys.modules[__name__], sys.argv[2:])
        return
    if len(sys.argv)==2 and sys.argv[1] in ('--async-peer','--async-peer-fp32','--async-peer-cpu',
                                              '--async-fp32','--async-cpu'):
        option=sys.argv[1]
        target=option.split('-')[-1] if option.endswith(('-fp32','-cpu')) else 'auto'
        async_test(False,peer='-peer' in option,target=target)
        return
    if sys.argv[1:] in (['--async'],['--async-results']):
        async_test(sys.argv[1]=='--async-results')
        return
    if sys.argv[1:]==['--check']:
        print('Package verified. No GPU work, enrollment or uploads.')
        return
    if sys.argv[1:]==['--results']:
        import compare
        import tune
        for name in ('memory-4.7','live-4.7'):
            path=WORK/name/'comparison.json'
            if path.is_file():
                print(tune.summary(json.loads(path.read_text('ascii'))))
        repeats = sorted(FOLDER.glob('repeat-*/received.txt'))
        last = results(repeats[-1].parent) if repeats else ''
        old=results(shared_folder()) or summary(WORK/RUN/'adaptive2')
        print('\n'.join(filter(None,[results(FOLDER), 'Previous trainer (4.49)\n'+old if old else '',
                                     'Latest repeat\n'+last if last else '',
                                     compare.results(WORK)])) or 'No saved test results yet.')
        return
    if sys.argv[1:] in (['--tune'],['--live-compare']):
        import tune
        if not WIN:
            os.umask(0o077)
        FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
        with locked():
            tune.standalone(sys.modules[__name__],sys.argv[1]=='--live-compare')
        return
    if sys.argv[1:] in (['--compare'],['--send-comparison']):
        import compare
        if not WIN:
            os.umask(0o077)
        FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
        with locked():
            if sys.argv[1]=='--send-comparison':
                path=WORK/'compare-4.5'/'latest.json'
                if not path.is_file():
                    raise RuntimeError('Run --compare first.')
                report=json.loads(path.read_text('ascii'))
                print(compare.summary(report))
                compare.offer_return(sys.modules[__name__],report)
            else:
                compare.run(sys.modules[__name__])
        return
    if sys.argv[1:]==['--setup']:
        FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
        with locked():
            if choose(WORK, setup_only=True):
                print('Setup ready. No training, enrollment or uploads.')
        return
    repeat=sys.argv[1:]==['--repeat']
    if sys.argv[1:] and not repeat:
        raise RuntimeError('Use --spk3-check, --tune, --live-compare, --async, --async-results, --compare, --send-comparison, --repeat, --setup, --check, --results or no arguments.')
    print('SENECA  |  Crowd-v1.7  |  GPU study   |   Beta 4.18\n')
    print('For a local memory test use TUNE.cmd or bash start.sh --tune.')
    print('Compare clients 4.49 and 4.60 locally with LIVE-COMPARE.cmd or bash start.sh --live-compare.')
    print('For the longer asynchronous run, use ASYNC.cmd or bash start.sh --async.')
    print('To volunteer for independent cross-checks, use ASYNC-PEER.cmd or bash start.sh --async-peer.')
    print('For a separate local before/after FLA test, use COMPARE.cmd or bash start.sh --compare.')
    if (FOLDER/'received.txt').is_file() and not repeat:
        print('This study was already submitted. Use --repeat for a new full study.')
        print(results(FOLDER) or 'No saved measurements available.')
        return
    if repeat:
        print('Repeat the full study after a receipt, or resume unfinished work. Enrollment limits apply.')
    print('Close CrowdGPT and games. Keep this window open until the receipt appears.')
    print('1. Compare BF16 Torch and compatible FLA 0.6.2. Test memory settings.')
    print('2. Train shared control weights with other testers in 3 short exchanges.')
    print('   Their clients can download the updated control weights. No raw reports are shared.')
    print('3. Test placement locally before the 24 + 600 reference steps.')
    print('   Up to 3 extra 32-step probes (30 min each max). PCIe and driver readings stay local.')
    print('Up to 15 min per probe or exchange, then 30 min + 3 h. Model and data up to 2.1 GB.')
    print('This sends completed test updates (~170 MB total), timings, losses, GPU family,')
    print('OS family and package versions to seneca-lm.net for private evaluation.')
    print('Includes VRAM capacity, memory plan and transfer timestamps. On failure it sends')
    print('a reason code, phase and step count. No personal files, device IDs or logs.')
    print('Two full benchmarks per public IP in 24 hours. An empty benchmark slot can')
    print('expire after 4 hours. Raw reference packets expire after 7 days. Private by default.')
    print('This test is separate from community training.')
    print('The 4.60 trainer reuses model files and keeps its benchmarks separate from 4.49.')
    print('Package downloads require separate approval. Use --setup to check without joining.')
    if input('Participate and send those test results automatically? [y/N] ').strip().lower() not in ('y','yes'):
        print('Cancelled.')
        return
    if not WIN:
        os.umask(0o077)
    FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
    with locked():
        folder=study_folder(repeat)
        try:
            submit(folder,publish=ask_public())
        finally:
            report=results(folder)
            if report:
                print('\n'+report)


def submit(folder=None, *, publish=False):
    folder=folder or FOLDER
    failed=folder/'failure.json'
    ready=failed.is_file() or all(complete(folder/str(n),n) for n in STEPS)
    if not ready:
        exe=choose(WORK)
        if exe is None:
            return
        if shutil.disk_usage(WORK).free<6*2**30:
            raise RuntimeError('Please free 6 GiB on the system disk.')
    study=call('study')
    if study.get('assignment')!=PLAN or study.get('beta4')!=LAB:
        raise RuntimeError('Study assignment changed. Check the SENECA page for the current launcher.')
    ticket,reply=reserve(folder)
    if reply['state'] in ('waiting','uploading'):
        if not ready:
            prepare_windows(exe)
            verify_windows(WORK/'windows.bin')
            data=checkpoint()
            verify(data)
            def launch(dest,n,case,relay=None,**options):
                return invoke(exe,data,dest,WORK/'cache',n,case=case,relay=relay,**options)
            from async_profile import ProfileCache
            run(folder,ticket,launch,tune_memory=True,cache=ProfileCache(WORK,exe))
        print('Packing verified updates...',flush=True)
        archive=package(folder)
        reply=upload(ticket,archive,publish=publish and not failed.exists())
    if reply['state']=='invalid':
        raise RuntimeError('Server validation failed. Please contact the study organizer.')
    (folder/'received.txt').write_text(reply['sha256'][:12],encoding='ascii')
    print('\nSubmission received. Receipt',reply['sha256'][:12],'-',reply['state'])
    if failed.is_file():
        print('Incomplete test. Private diagnostic received. No files to send.')
    else:
        if reply.get('publication') == 'summary-v1':
            print('Public summary requested. Both checks must pass. See https://seneca-lm.net/#results')
        else:
            print('No automatic publication requested for this upload.')
        print('You are done. No need to send files or keep this open.')

if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped. Reopen the same Async mode to resume.' if any(a.startswith('--async') for a in sys.argv) else 'Stopped. Reopen START to retry the incomplete stage.')
        sys.exit(130)
    except Exception as exc:
        print('Stopped:',str(exc)[:360])
        print('Reopen the same Async mode to resume.' if any(a.startswith('--async') for a in sys.argv) else 'Completed stages are saved. Reopen START to resume.')
        sys.exit(1)
