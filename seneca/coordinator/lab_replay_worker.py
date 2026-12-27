"""Opt-in, single-host verifier for idle Linux ROCm cards. Run separately."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from seneca.coordinator import lab_async, lab_replay
from seneca.coordinator.lab_intake import Inbox
from fastapi import HTTPException


def pci_address(index):
    # Query HIP's actual mapping, not the unrelated Linux card number. The
    # probe exits before checking idle VRAM. The worker must see just one GPU.
    code = """
import ctypes
hip = ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
count = ctypes.c_int()
buf = ctypes.create_string_buffer(32)
if (hip.hipGetDeviceCount(ctypes.byref(count)) or count.value!=1 or
        hip.hipDeviceGetPCIBusId(buf,len(buf),0)):
    raise SystemExit(1)
print(buf.value.decode('ascii').lower())
"""
    out = subprocess.check_output([sys.executable,'-I','-c',code],timeout=20,
            env=dict(os.environ,HIP_VISIBLE_DEVICES=str(index),CUDA_VISIBLE_DEVICES=str(index)),
            stdin=subprocess.DEVNULL).decode('ascii').strip()
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]',out):
        raise ValueError('Unknown HIP mapping')
    return Path('/sys/bus/pci/devices')/out


def idle(path):
    try:
        def value(name):
            return int((path/name).read_text().strip(),0)
        return (value('vendor')==0x1002 and value('mem_info_vram_total')>=30*2**30 and
                0<=value('mem_info_vram_used')<512*2**20 and 0<=value('gpu_busy_percent')<=5)
    except (OSError,ValueError):
        return False


class Replay:
    def __init__(self, job):
        self.job = job
        self.result = None

    def prepare(self, folder):
        if (len(self.job['base'])!=lab_async.SIZE or
                not 0<=self.job['block']<lab_async.SPEC['blocks']):
            raise ValueError('Invalid assignment')
        (folder/'base.bin').write_bytes(self.job['base'])
        (folder/'block').write_text(str(self.job['block']),'ascii')
        (folder/'replay').touch()

    def pump(self, folder):
        path = folder/'delta.bin'
        if self.result is None and path.is_file():
            self.result = path.read_bytes()


class FullReplay:
    """The GPU receives the verified prefix and block, never the candidate."""
    def __init__(self,journal,job):
        self.journal = journal
        self.job = job

    def prepare(self,folder):
        for item in self.job['history']:
            with (folder/f"{item['version']}.bin").open('xb') as f:
                self.journal.copy_packet(f,'version',item['version'],item['sha'],item['size'])
        spec = dict(block=self.job['block'],history=self.job['history'])
        snapshot = self.job.get('snapshot')
        if snapshot:
            spec['snapshot'] = snapshot
            # The CPU worker opens a private mmap, never a shared writable tensor.
            os.link(self.journal.snap_path(snapshot['version']), folder/'snapshot.bf16')
        (folder/'pilot.json').write_text(json.dumps(spec),'ascii')

    def pump(self,folder):
        pass


def check_result(result, job, index):
    """Keep the failure stage after the temporary GPU directory is removed."""
    status = result.get('status')
    if (status == 'ok' and result.get('backend') == 'ROCM'
            and (job.get('case') not in ('torch-cpu','torch-mps','torch-fp32')
                 or (result.get('precision')=='fp32' and result.get('kernel')=='torch'
                     and result.get('steps')==job['steps']))):
        return
    phase = result.get('phase')
    if phase not in ('startup', 'model', 'compile', 'optimizer', 'forward_backward',
                     'encode', 'exchange'):
        phase = 'unknown'
    if status == 'ok':
        status = 'unexpected_backend'
    elif status not in ('oom', 'failed', 'dependency', 'grad_error', 'kernel_fallback',
                        'runtime_exit', 'time_limit', 'unavailable', 'needs_adam8',
                        'low_budget', 'no_bf16', 'no_gpu', 'unexpected_gpu',
                        'centroid_outlier', 'retry_memory'):
        status = 'unknown'
    # Never echo the assignment, user identifiers, exception text or child logs.
    print(f"GPU replay failed gpu={index} block={job['block']} phase={phase} status={status}",
          flush=True)
    raise RuntimeError('GPU recomputation failed')


def replay_env(job, index):
    from seneca.full_wire import LONG
    env = dict(HIP_VISIBLE_DEVICES=str(index), CUDA_VISIBLE_DEVICES=str(index))
    if job.get('steps') == LONG['steps'] and job['case'] in ('torch-fp32','torch-mps','torch-cpu'):
        env['SENECA_DESKTOP_CAP'] = '24'
        if job['attempt'] > 1:
            # Recover from local encoding failures without changing the comparison.
            env['SENECA_VERIFIER_FP32_MOMENTS'] = '1'
    if job.get('steps') == LONG['steps'] and job['case'] == 'fla-tuned':
        # On the R9700 the large eager plan can exceed the centroid bound
        # after 40 steps. Start with the 256-token loss tiles. Only a
        # failed local replay can retry with higher precision Adam moments.
        # A completed comparison is final, including a rejected update.
        env['SENECA_DESKTOP_CAP'] = '16' if job['attempt'] < 3 else '24'
        if job['attempt'] > 1:
            env['SENECA_VERIFIER_FP32_MOMENTS'] = '1'
    return env


def try_lock(handle):
    import fcntl
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def once(store, devices, compute, deadline, queue=lab_replay, *, locks=None, ready=None):
    for index,path in devices:
        if ready is not None and index not in ready:
            continue
        with ExitStack() as held:
            # Never spend a replay attempt on an occupied card. Check idle
            # again under the lock and keep it through the comparison.
            if locks is not None:
                handle = held.enter_context((locks/f'gpu{index}.lock').open('a'))
                if not try_lock(handle):
                    continue
            if not idle(path) or time.monotonic() >= deadline:
                continue
            job = queue.claim(store)
            if job is None:
                return False
            try:
                run_claim(store, job, index, path, compute, deadline, queue)
            finally:
                devices.append(devices.pop(devices.index((index,path))))
            return True
    return False


def run_claim(store, job, index, path, compute, deadline, queue):
    try:
        heartbeat = 0
        def check():
            nonlocal heartbeat
            now = time.monotonic()
            if now>=deadline:
                raise TimeoutError('Worker budget reached')
            if now>=heartbeat:
                if not queue.renew(store,job):
                    raise InterruptedError('Lease lost')
                heartbeat = now+30
        check()
        delta = compute(job,index,path,check)
        check()
        if delta is None or not queue.finish(store,job,delta):
            raise RuntimeError('No valid replay')
        print('Replay comparison recorded',flush=True)
    except Exception as exc:
        queue.finish(store,job)
        print('Replay unavailable:',type(exc).__name__,flush=True)


def checkpoint(journal, model):
    """Materialize 16 verified updates at a time in precisely the client's BF16 order."""
    from seneca.full_wire import LONG, SNAP_BYTES
    with journal.write() as db:
        prev = db.execute("SELECT COALESCE(MAX(version),0) FROM snapshots").fetchone()[0]
        end = prev + LONG['interval']
        if journal.head(db)<end:
            return
        snap = journal.snapshot(db,prev)
        packets = journal.history(db,end-1)
        row = db.execute('SELECT base,sha,size FROM turns WHERE version=?',(end,)).fetchone()
        packets.append(dict(version=end,lag=end-1-row['base'],sha=row['sha'],size=row['size']))
    from protocol import sha
    from safetensors.torch import load_file
    import torch
    import full_gpu
    import shutil
    if shutil.disk_usage(journal.path.parent).free < 8*1024**3:
        raise RuntimeError('Insufficient snapshot space')
    job = dict(history=packets,block=0,snapshot=snap)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    with tempfile.TemporaryDirectory(dir=journal.path.parent) as temp:
        wd = Path(temp)
        FullReplay(journal,job).prepare(wd)
        def initial(part):
            content = load_file(str(model/f'{part}_bf16.safetensors'), device='cpu')
            return next(iter(content.values()))
        tensors = full_gpu.replay(wd,initial('model'),initial('engram'))
        raw = wd/'ready.bf16'
        with raw.open('xb') as f:
            for tensor in tensors:
                for chunk in tensor.reshape(-1).split(4<<20):
                    if chunk.dtype!=torch.bfloat16 or not torch.isfinite(chunk).all():
                        raise ValueError('Bad checkpoint values')
                    chunk.view(torch.int16).numpy().tofile(f)
            f.flush()
            os.fsync(f.fileno())
        if raw.stat().st_size != SNAP_BYTES:
            raise ValueError('Wrong checkpoint geometry')
        digest = sha(raw)
        raw.replace(journal.snap_path(end))
        with journal.write() as db:
            db.execute('INSERT INTO snapshots VALUES(?,?)',(end,digest))
        print('Saved verified BF16 snapshot',end,flush=True)


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit',type=Path,required=True,help='Reviewed extracted SENECA-Lab directory')
    p.add_argument('--cache',type=Path,required=True,help='Private directory with windows.bin')
    p.add_argument('--model',type=Path,required=True,help='Frozen BF16 checkpoint directory')
    p.add_argument('--full',action='store_true',help='Verify full SPK3 + Q4 updates instead of controls')
    p.add_argument('--devices',type=int,nargs='+',required=True,help='Allowed HIP indices')
    p.add_argument('--locks',type=Path,help='Directory shared with other local GPU jobs')
    p.add_argument('--minutes',type=int,default=60)
    p.add_argument('--attempts',type=int,default=3)
    args = p.parse_args()
    if (not 1<=args.minutes<=1440 or not 1<=args.attempts<=72 or
            any(i<0 for i in args.devices) or os.getenv('SENECA_LAB_REPLAY')!='1'):
        p.error('Explicit replay opt-in and bounded hardware and time limits required')
    if any(v in os.environ for v in ('HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES')):
        p.error('Use a dedicated service with an explicit device list and no inherited device mask')
    os.umask(0o077)
    home = Path(os.environ['SENECA_LAB_INBOX']).resolve()
    if not (home/'jobs.sqlite3').is_file():
        p.error('Start the private lab inbox first')
    store = Inbox(home)
    locks = args.locks or args.cache
    lock = (home/'replay.lock').open('a+b')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    queue = lab_replay
    expanded = args.full and os.getenv('SENECA_LAB_ASYNC_46')=='1'
    if args.full:
        from seneca.coordinator import lab_full
        if os.getenv('SENECA_LAB_FULL_PILOT')!='1' or not (home/'full-v2.sqlite3').is_file():
            p.error('Start the verified pilot first and explicitly enable full replays')
        queue = lab_full
        store = lab_full.Journal(store)
        if expanded:
            inbox = store.inbox
            primary = lab_full.Journal(inbox,long=True)
            batches = [store]
            prefer_long = True
            next_snapshot = 0
    else:
        lab_async.init(store)
    sys.path.insert(0,str(args.kit.resolve()/'kit'))
    from protocol import verify, verify_windows
    from session import invoke
    if args.full:
        import full_wire
        if full_wire.SPEC!=queue.SPEC or (expanded and full_wire.LONG!=queue.LONG):
            p.error('Wrong GPU kit protocol')
    verify(args.model)
    verify_windows(args.cache/'windows.bin')
    devices = [(i,pci_address(i)) for i in dict.fromkeys(args.devices)]
    if len(set(path for _,path in devices))!=len(devices):
        p.error('Ambiguous device mapping')

    def compute(job,index,path,check):
        case = job['case']
        if expanded and job.get('steps')==full_wire.LONG['steps'] and case in ('torch-cpu','torch-mps','torch-fp32'):
            # Trusted ROCm replay uses the same precision and the Torch implementation.
            case = 'torch-fp32'
        elif case not in lab_async.PROBES or case=='torch-production':
            raise ValueError('Invalid test profile')
        relay = FullReplay(store,job) if args.full else Replay(job)
        with tempfile.TemporaryDirectory(dir=args.cache) as temp:
            def guard():
                check()
                if (locks/'STOP').exists() or (home/'STOP').exists():
                    raise InterruptedError('Stop requested')
            guard()
            extra = replay_env(job, index)
            if 'SENECA_VERIFIER_FP32_MOMENTS' in extra:
                print(f"GPU replay retry gpu={index} block={job['block']} Adam moments=FP32",flush=True)
            result = invoke(sys.executable,args.model,Path(temp),args.cache/'replay-cache',
                            (job['steps'] if args.full else lab_async.SPEC['steps_per_exchange']),
                            case=case,relay=relay,check=guard,
                            extra=extra)
            check_result(result, job, index)
            if args.full:
                return (Path(temp)/'packet.bin').read_bytes()
            return relay.result

    deadline = time.monotonic()+args.minutes*60
    remaining = args.attempts
    while remaining and time.monotonic()<deadline:
        if (locks/'STOP').exists() or (home/'STOP').exists():
            return
        candidates = [store]
        if expanded:
            # One writer and one shared GPU lock for both protocol versions.
            while (len(batches)<lab_full.LEGACY_BATCHES and
                   (home/lab_full.legacy_name(len(batches))).exists()):
                batches.append(lab_full.Journal(inbox,cohort=len(batches)))
            # Rebuild from the last durable prefix on restart. A transient
            # checkpoint failure must not stop checks for either queue.
            if time.monotonic() >= next_snapshot:
                try:
                    checkpoint(primary,args.model)
                except (OSError,ValueError,RuntimeError) as exc:
                    next_snapshot = time.monotonic()+120
                    print('Snapshot delayed:',type(exc).__name__,flush=True)
            candidates = ([primary]+batches if prefer_long else batches+[primary])
        # Take one initial sample across all queues, without reserving
        # an idle card while waiting for the second sample.
        ready = {i for i,path in devices if idle(path)}
        if ready:
            time.sleep(3)
        if (locks/'STOP').exists() or (home/'STOP').exists():
            return
        for store in candidates:
            try:
                if once(store,devices,compute,deadline,queue,locks=locks,ready=ready):
                    remaining -= 1
                    if expanded:
                        prefer_long = store is not primary
                    break
            except HTTPException as exc:
                if not expanded or exc.status_code != 410:
                    raise
        else:
            time.sleep(10)


if __name__=='__main__':
    main()
