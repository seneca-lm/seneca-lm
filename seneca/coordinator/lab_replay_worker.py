"""Opt-in, single-host verifier for idle Linux ROCm cards. Run separately."""
import argparse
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
        (folder/'pilot.json').write_text(json.dumps(spec),'ascii')

    def pump(self,folder):
        pass


def once(store, devices, compute, deadline, queue=lab_replay):
    for index,path in devices:
        if not idle(path):
            continue
        job = queue.claim(store)
        if job is None:
            return False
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
        finally:
            # Give another device first choice after a failure.
            devices.append(devices.pop(devices.index((index,path))))
        return True
    return False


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
    if args.full:
        from seneca.coordinator import lab_full
        if os.getenv('SENECA_LAB_FULL_PILOT')!='1' or not (home/'full-v2.sqlite3').is_file():
            p.error('Start the verified pilot first and explicitly enable full replays')
        queue = lab_full
        store = lab_full.Journal(store)
    else:
        lab_async.init(store)
    sys.path.insert(0,str(args.kit.resolve()/'kit'))
    from protocol import verify, verify_windows
    from session import invoke
    if args.full:
        import full_wire
        if full_wire.SPEC!=queue.SPEC:
            p.error('Wrong GPU kit protocol')
    verify(args.model)
    verify_windows(args.cache/'windows.bin')
    devices = [(i,pci_address(i)) for i in dict.fromkeys(args.devices)]
    if len(set(path for _,path in devices))!=len(devices):
        p.error('Ambiguous device mapping')

    def compute(job,index,path,check):
        case = job['case']
        if case not in lab_async.PROBES or case=='torch-production':
            raise ValueError('Invalid test profile')
        relay = FullReplay(store,job) if args.full else Replay(job)
        with (locks/f'gpu{index}.lock').open('a') as gpu_lock, tempfile.TemporaryDirectory(dir=args.cache) as temp:
            fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            def guard():
                check()
                if (locks/'STOP').exists() or (home/'STOP').exists():
                    raise InterruptedError('Stop requested')
            # Confirm a second idle sample immediately before spawning. Only
            # trusted local code and an allowlisted case reach the GPU child.
            time.sleep(3)
            if not idle(path):
                raise InterruptedError('GPU in use')
            result = invoke(sys.executable,args.model,Path(temp),args.cache/'replay-cache',
                            (queue.SPEC['steps'] if args.full else lab_async.SPEC['steps_per_exchange']),
                            case=case,relay=relay,check=guard,
                            extra={'HIP_VISIBLE_DEVICES':str(index),'CUDA_VISIBLE_DEVICES':str(index)})
            if result.get('status')!='ok' or result.get('backend')!='ROCM':
                raise RuntimeError('GPU recomputation failed')
            if args.full:
                return (Path(temp)/'packet.bin').read_bytes()
            return relay.result

    deadline = time.monotonic()+args.minutes*60
    remaining = args.attempts
    while remaining and time.monotonic()<deadline:
        if (locks/'STOP').exists() or (home/'STOP').exists():
            return
        if once(store,devices,compute,deadline,queue):
            remaining -= 1
        else:
            time.sleep(10)


if __name__=='__main__':
    main()
