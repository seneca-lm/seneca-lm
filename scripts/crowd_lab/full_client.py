"""Fixed SENECA API. The offline GPU process receives only checked numeric packets."""
import http.client
import json
import os
import re
import shutil
import ssl
from pathlib import Path
import tempfile
import secrets
import time
from hashlib import sha256
import urllib.error
import urllib.request

from full_wire import LONG as SPEC, BASE, LIMIT, SNAP_BYTES, weight
from online import save
from protocol import RELEASE, RUN, sha
from profiles import ASYNC_PROFILES, FP32, precision
from transfer import SITE, EnrollmentFull, NoRedirect, Nope, PeerUnavailable


class _Retryable(Nope):
    """Only the saved Async upload loop retries these transport failures."""
    def __init__(self, delay=0, *, conflict=False):
        super().__init__('Async transfer interrupted. Reopen the same mode to resume.')
        self.delay = delay
        self.conflict = conflict


def request(path, ticket=None, *, body=None, headers=None, length=None):
    # Use the same application identity as the Beta 4 study transport.
    headers = {'User-Agent':'SENECA-Lab/1.0', 'X-Seneca-Study':RUN,
               'Cache-Control':'no-store', **(headers or {})}
    if ticket:
        headers['Authorization'] = 'Bearer '+ticket
    method = 'GET' if body is None else 'PUT' if body else 'POST'
    prefix = '/full/' if path=='legacy-receipt' else '/full-long/'
    if path=='legacy-receipt':
        path='receipt'
    req = urllib.request.Request(SITE+prefix+path, data=body, headers=headers, method=method)
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=6 if path=='receipt' else 60) as reply:
            raw = reply.read((length or 8192)+1)
            if length is None:
                return json.loads(raw)
            if len(raw)==length:
                return raw
    except urllib.error.HTTPError as error:
        error.close()
        if error.code in (410,429) and (path=='study' or method=='POST'):
            if error.code==410:
                raise EnrollmentFull('The Async study has ended.',phase='closed') from None
            if error.headers and error.headers.get('X-Seneca-Limit'):
                raise EnrollmentFull.from_headers(error.headers) from None
            raise EnrollmentFull('All study blocks are assigned.',phase='assignments') from None
        if error.code==409 and method=='PUT':
            # A timed-out PUT may finish just after we query the saved offset.
            raise _Retryable(conflict=True) from None
        if error.code in (408,429,500,502,503,504,520,521,522,523,524):
            retry=(error.headers or {}).get('Retry-After','').strip()
            if retry and (not re.fullmatch('[0-9]{1,3}',retry) or int(retry)>60):
                raise Nope('Server requested a longer pause. Reopen Async later.') from None
            raise _Retryable(int(retry or 0)) from None
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
        if isinstance(getattr(error,'reason',error),ssl.SSLError):
            raise Nope('Secure connection failed.') from None
        raise _Retryable() from None
    except ValueError:
        pass
    raise Nope('Pilot unavailable, closed or interrupted')


# Older desktop adapters wrap request() with a sequential byte counter. All
# parallel transfer events now come from the single ordered writer instead.
_part_request = request
PARALLEL_HISTORY = True


def available(*,peer=False):
    info = request('study')
    if info.get('spec') != SPEC:
        raise Nope('Extended Async run closed or package incompatible.')
    if info['version'] >= SPEC['versions']:
        raise EnrollmentFull('Extended Async run closed.',phase='closed')
    if peer and info.get('peers')!='blind-v1':
        raise PeerUnavailable('Peer checks are currently unavailable. Use regular Async instead.')
    return info


def history(folder, ticket, assignment, check):
    packets = assignment['history']
    if (type(assignment['block']) is not int or not 0 <= assignment['block'] < SPEC['assignments']
            or type(assignment['base']) is not int or not 0 <= assignment['base'] < SPEC['versions']
            or not isinstance(packets,list) or len(packets)!=assignment['base']%SPEC['interval']):
        raise Nope('Wrong version')
    first = assignment['base']-len(packets)
    snap = assignment.get('snapshot')
    if bool(first)!=bool(snap) or (first and (snap['version']!=first or snap['size']!=SNAP_BYTES)):
        raise Nope('Wrong snapshot')
    # Cache one snapshot and only the updates after it. Resume at a checked
    # part boundary. An incomplete file never reaches the offline worker.
    for index, item in enumerate(packets,first+1):
        if (item['version']!=index or type(item['size']) is not int or
                not BASE < item['size'] <= LIMIT or not 0 <= item['lag'] < index):
            raise Nope('Invalid update metadata')
        weight(item['lag'])
    for index in range(1,first+1):
        (folder/f'{index}.bin').unlink(missing_ok=True)
    from async_download import Progress, fetch
    progress = Progress(([snap] if first else [])+packets, assignment.get('_event', lambda *a, **k: None))
    cache = assignment.get('_cache')

    def download(dest, route, item):
        def link():
            if assignment.get('mirror') is True:
                try:
                    reply = request('mirror/'+route, ticket)
                    if isinstance(reply, dict):
                        return reply.get('url')
                except (RuntimeError, ValueError, OSError):
                    pass
            return None

        def source(pos, length):
            return _part_request(f'{route}/{pos}', ticket, length=length)

        fetch(dest, item, SPEC['part'], check, source, link, cache, progress)

    if first:
        download(folder/'snapshot.bf16',f'snapshot/{first}',snap)
    for index, item in enumerate(packets,first+1):
        download(folder/f'{index}.bin',f'packet/{index}',item)


class Pilot:
    def __init__(self, folder, assignment):
        self.folder = folder
        self.assignment = assignment
        self.progress = None

    def prepare(self, wd):
        for item in self.assignment['history']:
            name = str(item['version'])+'.bin'
            shutil.copyfile(self.folder/name, wd/name)
        snap=self.assignment.get('snapshot')
        if snap:
            shutil.copyfile(self.folder/'snapshot.bf16',wd/'snapshot.bf16')
        save(wd/'pilot.json',dict(block=self.assignment['block'],history=self.assignment['history'],snapshot=snap))

    def pump(self, wd):
        pass  # The worker must exit before the numerical packet is submitted.



def read_checks(ticket, *, legacy=False, count=None):
    data=request('legacy-receipt' if legacy else 'receipt',ticket)
    rows=data['checks']
    if count is not None:
        if not isinstance(rows,list) or len(rows)<count:
            raise ValueError
        rows=rows[:count]
    if not isinstance(rows,list) or not 1<=len(rows)<=SPEC['turns']:
        raise ValueError
    counts=dict(accepted=0,rejected=0,pending=0,failed=0,delayed=0)
    cosines=[]
    ratios=[]
    for i,row in enumerate(rows):
        if row['turn']!=i:
            raise ValueError
        state=row['state']
        if state in ('accepted','rejected','matched','disputed'):
            if state in ('matched','disputed'):
                counts[state]=counts.get(state,0)+1
            else:
                counts[state]+=1
            if state=='accepted' and row['lag']>0:
                counts['delayed']+=1
            for name in ('controls','sparse','spk3','engram','all'):
                metric=row['metrics'][name]
                cosine,ratio=metric['cosine'],metric['ratio']
                if not -1<=cosine<=1 or not 1<=ratio<=1e9:
                    raise ValueError
                cosines.append(cosine)
                ratios.append(ratio)
        elif state in ('queued','running','comparing'):
            counts['pending']+=1
        elif state in ('closed','failed','uploading'):
            counts['failed']+=1
        else:
            raise ValueError
    if count is not None:
        # One letter per submitted block. Never forward receipt IDs or server text.
        labels={'accepted':'A','rejected':'R','queued':'P','running':'P','comparing':'P',
                'matched':'V','disputed':'D'}
        counts['phase']=''.join(labels.get(row['state'],'F') for row in rows)
    return dict(total=len(rows),cosine=min(cosines,default=None),
                ratio=max(ratios,default=None),**counts)


def show_receipt(root,event):
    try:
        ticket=(root/'session.token').read_text('ascii').strip()
        if not re.fullmatch('[A-Za-z0-9_-]{43}',ticket):
            raise ValueError
        event('full_checks',**read_checks(ticket,legacy=root.name=='full-study'))
    except (OSError,ValueError,TypeError,KeyError,AttributeError,Nope):
        event('checks_unavailable')


def session_dir(root,ticket):
    return root/'pilot-v3'/sha256(ticket.encode('ascii')).hexdigest()


class AsyncPlan:
    """Keep the winning plan and board check in memory for one activation only."""
    def __init__(self, path, launch, check, *, cache=None, optimize=True, direct=False):
        self.choice=None
        self.profile=None
        self.mps_safe=False
        self.cache=cache
        self.path=path
        self.optimize=optimize
        self.direct=direct
        if path.exists() and any(re.fullmatch('[a-f0-9]{32}',p.name) for p in path.iterdir()):
            # Resume pending transfers first. Only probe if a new block needs computing.
            return
        self.prepare(launch,check)

    def prepare(self, launch, check):
        if self.profile:
            return self.profile
        if not self.optimize or getattr(self.cache,'single',None):
            self.profile=self.cache.quick(self.path,launch,check,direct=self.direct)
            return self.profile
        check()
        # A forced benchmark always measures this activation, including after a retry.
        self.path.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path) as temp:
            self.calibrate(Path(temp),launch,check)
        if self.cache:
            self.cache.remember(self.profile)
        return self.profile

    def calibrate(self, setup, launch, check):
        from benchmark import calibrate
        import tune
        report=calibrate(setup,launch)
        self.profile=report['selected']
        if not self.profile:
            from async_profile import ProfileFailed
            raise ProfileFailed('No BF16 plan')
        # Do not reserve a model version until local probes have finished.
        from placement_test import candidate
        if candidate(report['trials'][self.profile]):
            check()
            self.choice=tune.compare(setup/'memory',launch,self.profile)
        check()

    def run(self, launch, dest, case, relay, check):
        if case=='torch-mps':
            check()
            if self.mps_safe:
                return launch(dest,SPEC['steps'],case,relay,retry=True)
            result=launch(dest,SPEC['steps'],case,relay)
            # Only restart a failed local computation. Never replace an upload,
            # retry a timeout or cancel, or change the device, block or FP32 profile.
            if result['status'] not in ('oom','centroid_outlier','grad_error','kernel_fallback') and not (
                    result['status']=='failed' and result.get('phase') in
                    ('model','compile','optimizer','forward_backward')):
                return result
            check()
            if (dest/'packet.bin').exists():
                raise Nope('Unexpected packet after failed MPS attempt')
            if (dest/'run.log').exists():
                (dest/'run.log').replace(dest/'first-attempt.log')
            self.mps_safe=True
            print('MPS | Retrying this block once with the serial FP32 plan.',flush=True)
            return launch(dest,SPEC['steps'],case,relay,retry=True)
        if self.choice and case==self.profile:
            # A failed attempt must never leave a packet that resume could send.
            # Stage on the same volume and publish only a completed local update.
            with tempfile.TemporaryDirectory(dir=dest) as scratch:
                work=Path(scratch)
                result=launch(work,SPEC['steps'],case,relay,tuning=self.choice['plan'],
                              extra=self.choice['extra'])
                check()
                if result['status']=='ok':
                    (work/'packet.bin').replace(dest/'packet.bin')
                    return result
            self.choice=None
            if result['status'] not in ('oom','failed','identity_unavailable','runtime_exit','grad_error'):
                return result
            print('Retrying this block with the original memory plan.',flush=True)
            check()
            return launch(dest,SPEC['steps'],case,relay,retry=True)
        check()
        return launch(dest,SPEC['steps'],case,relay)


def encode_block(launch, dest, best, relay, check, placement):
    """Retry a finite centroid outlier once, before the first upload byte."""
    cache = placement.cache if placement else None
    if cache and cache.use_host_adam(best):
        check()
        trial = launch(dest,SPEC['steps'],best,relay,host_adam='saved')
        if trial['status']=='ok':
            return trial
        cache.host_adam(best,False)
        # The RAM guard runs before the first microstep. Only that specific
        # failure can restart on the normal plan without repeating training.
        if trial['status']!='retry_memory' or (dest/'packet.bin').exists():
            return trial
        check()
    trial=(placement.run(launch,dest,best,relay,check) if placement else
           launch(dest,SPEC['steps'],best,relay))
    if trial['status']!='centroid_outlier':
        return trial
    if best in ('torch-cpu','torch-mps'):
        # CPU and the final MPS fallback already use FP32 Adam.
        from async_profile import EncodeFailed
        raise EncodeFailed('Async update outside the numeric limit. No upload for this block.')
    check()
    if (dest/'packet.bin').exists():
        raise Nope('Unexpected packet after failed encoding')
    if (dest/'run.log').exists():
        (dest/'run.log').replace(dest/'first-attempt.log')
    trial=launch(dest,SPEC['steps'],best,relay,host_adam=True)
    if trial['status']=='retry_memory':
        from async_profile import ProfileFailed
        raise ProfileFailed('FP32 Adam needs about 12 GiB free in system RAM. No upload.', 'retry_memory')
    if trial['status']!='ok':
        from async_profile import EncodeFailed
        raise EncodeFailed('Async update retry failed. No upload for this block. Check run.log and free system RAM.')
    return dict(trial,learn_host_adam=True)


def pace_headers(steps=None, speed=None):
    """Report only coarse speed and block progress after standalone consent."""
    headers={'X-Seneca-Pace':'v1'}
    if type(steps) is int and 0<=steps<=SPEC['steps']:
        headers['X-Seneca-Steps']=str(steps)
    if type(speed) in (float,int) and 0<speed<=200000:
        unit=100 if speed>=1000 else 10
        headers['X-Seneca-Tps']=str(max(1,unit*round(speed/unit)))
    return headers


class _ReviewEnded(Exception):
    """This turn is terminal. Do not retry its upload or abort the session."""


_BACKOFF = (2, 4, 8, 16, 32)
_SUBMITTED = ('queued','running','accepted','rejected','failed','matched','disputed','comparing')


def _valid_state(state,offset,size):
    return state in _SUBMITTED if offset==size else state=='uploading'


def _resume_offset(current, original, pos, end, size, digest, profile, conflict):
    # Accept at most the single PUT that was in flight. Never skip forward
    # based on a response for another block, model, peer role or packet.
    if not isinstance(current,dict) or any(current.get(k)!=original.get(k)
            for k in ('epoch','base','block','history','snapshot','role')):
        raise Nope('Saved assignment changed')
    if current.get('role')=='reviewer' and current.get('state')=='failed':
        raise _ReviewEnded(original['epoch'])
    offset=current.get('offset')
    if (type(offset) is not int or offset not in (pos,end)
            or (conflict and offset==pos)
            or current.get('sha')!=(digest if offset else None)
            or current.get('profile')!=(profile if offset else original.get('profile'))
            or not _valid_state(current.get('state'),offset,size)):
        raise Nope('Could not confirm the saved update. Keeping the local packet.')
    return offset


def _send_packet(packet,ticket,turn,assignment,profile,size,digest,peer_headers,check,cancel,event):
    headers={'X-Pilot-Epoch':assignment['epoch'],'X-Packet-Size':str(size),
             'X-Packet-SHA256':digest,'X-Seneca-Profile':profile,
             'Content-Type':'application/octet-stream'}
    pos=assignment['offset']
    retries=0
    resync=conflict=False
    end=pos
    with packet.open('rb') as f:
        while pos<size:
            try:
                if resync:
                    cancel()
                    # The existing ticket and turn recover the original assignment.
                    # Reconcile before any heartbeat: a sealed reviewer is already done.
                    current=request(f'turn/{turn}',ticket,body=b'',headers=peer_headers)
                    pos=_resume_offset(current,assignment,pos,end,size,digest,profile,conflict)
                    resync=conflict=False
                    if pos==size:
                        return
                end=pos
                check()
                f.seek(pos)
                data=f.read(SPEC['part'])
                end=min(pos+SPEC['part'],size)
                if len(data)!=end-pos:
                    raise Nope('Saved packet changed')
                reply=request(f'turn/{turn}/{pos}',ticket,body=data,headers=headers)
                if not isinstance(reply,dict) or reply.get('offset')!=end:
                    raise Nope('Upload position changed')
                if not _valid_state(reply.get('state'),end,size):
                    raise Nope('Missing verification receipt')
                pos=end
            except _Retryable as error:
                if retries>=len(_BACKOFF):
                    raise Nope('Upload interrupted. Reopen the same Async mode to resume.') from None
                seconds=max(error.delay,_BACKOFF[retries])
                retries+=1
                resync=True
                conflict=conflict or error.conflict
                event('upload',eta=seconds)
                for _ in range(seconds):
                    cancel()
                    time.sleep(1)


def submit_turn(root,ticket,turn,launch,check,event,epoch=None,placement=None,monitor=None):
    try:
        return _submit_turn(root,ticket,turn,launch,check,event,epoch,placement,monitor)
    except _ReviewEnded as ended:
        folder=session_dir(root,ticket)/ended.args[0]
        (folder/str(turn)/'packet.bin').unlink(missing_ok=True)
        event('review_ended')
        return folder


def _submit_turn(root,ticket,turn,launch,check,event,epoch,placement,monitor):
    from benchmark import calibrate
    check()
    backend=getattr(getattr(placement,'cache',None),'peer_backend',None)
    share=backend and getattr(placement.cache,'share_pace',False)
    cancel=check
    peer_headers=None
    if backend:
        profile=placement.prepare(launch,check)
        extra={}
        if share:
            rates=getattr(placement.cache,'peer_rates',{})
            extra=pace_headers(speed=rates.get(profile))
        if (backend not in ('CUDA','ROCM','CPU','MPS') or profile not in ASYNC_PROFILES
                or (backend=='CPU')!=(profile=='torch-cpu') or (backend=='MPS')!=(profile=='torch-mps')):
            raise Nope('Missing peer profile')
        peer_headers={
            'X-Seneca-Peer':'blind-v1','X-Seneca-Backend':backend,'X-Seneca-Profile':profile,
            'X-Seneca-Memory':placement.cache.memory_tier,'X-Seneca-Trainer':RELEASE,**extra}
        assignment=request(f'turn/{turn}',ticket,body=b'',headers=peer_headers)
        if assignment.get('role') not in ('producer','reviewer'):
            raise Nope('Server did not confirm peer mode')
        event('peer_role',phase=assignment['role'])
    else:
        assignment=request(f'turn/{turn}',ticket,body=b'')
        if assignment.get('role')=='reviewer':
            raise Nope('Resume this session with ASYNC-PEER.')
    if (not re.fullmatch('[a-f0-9]{32}',assignment['epoch'])
            or (epoch and epoch!=assignment['epoch'])):
        raise Nope('Pilot changed')
    epoch=assignment['epoch']
    paced=share and assignment.get('pace')=='v1'
    if (paced or assignment.get('role')=='reviewer') and assignment['state']=='uploading':
        # Downloads and compilation may each outlast a lease. Only the
        # foreground client may extend it, up to the coordinator's hard cap.
        original_check=check
        next_beat=0
        relay=None
        def check():
            nonlocal next_beat
            original_check()
            if time.monotonic()>=next_beat:
                headers={'X-Pilot-Epoch':epoch}
                if paced:
                    frame=getattr(relay,'progress',None) or {}
                    headers.update(pace_headers(frame.get('steps'),frame.get('speed')))
                reply=request(f'peer/{turn}/heartbeat',ticket,body=b'',headers=headers)
                if (paced and assignment['role']=='reviewer' and reply.get('active') is False
                        and reply.get('state')=='failed'):
                    raise _ReviewEnded(epoch)
                if reply.get('active') is not True:
                    raise Nope('Review no longer active')
                next_beat=time.monotonic()+(15 if paced else 45)
        check()
        original_launch=launch
        def launch(*args,**kwargs):
            return original_launch(*args,**kwargs,progress_check=check)
    folder=session_dir(root,ticket)/epoch
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/str(turn)
    packet=dest/'packet.bin'
    if assignment['state']=='uploading':
        learn_host_adam = False
        if not packet.exists():
            if assignment['offset']:
                raise Nope('Cannot replace partially sent packet')
            best=placement.prepare(launch,check) if placement else calibrate(folder,launch)['selected']
            if not best:
                raise Nope('No BF16 plan')
            if monitor:
                monitor.block(turn,best)
            event('download')
            history(folder, ticket, dict(assignment, _cache=root.parent/'async-cache-v3',
                                         _event=event), check)
            dest.mkdir(exist_ok=True)
            plan=dict(profile=best,block=assignment['block'],history=assignment['history'],snapshot=assignment.get('snapshot'))
            save(dest/'plan.json',plan)
            relay=Pilot(folder,assignment)
            started=time.monotonic()
            trial=encode_block(launch,dest,best,relay,check,placement)
            if trial['status']!='ok' or not packet.exists():
                if trial['status']=='failed' and trial.get('phase')=='encode':
                    from async_profile import EncodeFailed
                    raise EncodeFailed('Async update encoding failed. Nothing was uploaded for this block. Check run.log.')
                if placement and placement.cache:
                    from async_profile import ProfileFailed
                    if trial['status']!='time_limit':
                        placement.cache.forget()
                    raise ProfileFailed('Training block failed. Check free memory and the local run.log.',trial['status'])
                raise Nope('Incomplete local update')
            learn_host_adam = trial.get('learn_host_adam') is True
            if backend or best in FP32:
                if ((backend and trial.get('backend')!=backend) or trial.get('kernel')!=best.split('-')[0]
                        or trial.get('precision')!=precision(best) or trial.get('steps')!=SPEC['steps']):
                    packet.unlink()
                    raise Nope('Peer profile changed during computation')
                if paced:
                    rates[best]=trial.get('tok_s')
                    placement.cache.peer_rates=rates
                    relay.progress=dict(steps=SPEC['steps'],speed=trial.get('tok_s'))
                    next_beat=0
                if backend:
                    save(dest/'plan.json',dict(plan,backend=backend,role=assignment['role'],trainer=RELEASE))
            if placement and placement.cache and placement.direct:
                # Direct has no local probe. Only remember a completed GPU block.
                placement.cache.remember(best)
            if monitor:
                monitor.cache.measure(best,time.monotonic()-started)
        plan=json.loads((dest/'plan.json').read_text('ascii'))
        best=plan['profile']
        size=packet.stat().st_size
        digest=sha(packet)
        if (best not in ASYNC_PROFILES or type(assignment.get('offset')) is not int or
                (backend and (plan.get('backend'),plan.get('role'),best,plan.get('trainer'))!=
                 (backend,assignment['role'],profile,RELEASE)) or
                plan['block']!=assignment['block'] or plan.get('snapshot')!=assignment.get('snapshot') or plan['history']!=assignment['history']
                or assignment['profile'] not in (None,best)
                or assignment['sha']!=(digest if assignment['offset'] else None) or not BASE<size<=LIMIT
                or not 0<=assignment['offset']<size or assignment['offset']%SPEC['part']):
            raise Nope('Saved assignment changed')
        event('upload')
        _send_packet(packet,ticket,turn,assignment,best,size,digest,peer_headers,check,cancel,event)
        if learn_host_adam and placement and placement.cache:
            placement.cache.host_adam(best,True)
    elif assignment['state'] not in _SUBMITTED:
        raise Nope('Pilot closed')
    packet.unlink(missing_ok=True)
    event('submitted',steps=turn+1,total=SPEC['turns'])
    return folder


def participate(root,ticket,launch,check,event,*,tune_memory=False,cache=None,direct=False,monitor=None):
    placement=monitor.plan if monitor else None
    if placement is None and (tune_memory or cache is not None):
        placement=AsyncPlan(session_dir(root,ticket),launch,check,cache=cache,optimize=tune_memory,direct=direct)
        if monitor:
            monitor.plan=placement
    folder=None
    for turn in range(SPEC['turns']):
        check()
        if monitor and monitor.stopping():
            return False
        folder=submit_turn(root,ticket,turn,launch,check,event,folder.name if folder else None,placement,monitor)
        if monitor:
            monitor.submitted(turn+1)
    for index in range(1,SPEC['versions']+1):
        (folder/f'{index}.bin').unlink(missing_ok=True)
    (folder/'snapshot.bf16').unlink(missing_ok=True)
    (root/'finished').touch()
    if monitor is None:
        show_receipt(root,event)
    return True


def study_folder(root, start, *, peer=False):
    """Keep consent scopes independent, including partially uploaded turns."""
    if start:
        return root/('full-peer' if peer else 'full-long')
    folders = [root/'full-long', root/'full-peer']
    return max((p for p in folders if (p/'session.token').is_file()),
               key=lambda p: (p/'session.token').stat().st_mtime_ns,
               default=root/'full-study')


def reserve(app,root):
    if not (root/'finished').is_file():
        result=app.reserve(root,mode='async')
        # Receipts follow the last successful reservation, including resumes.
        if (root/'session.token').is_file():
            os.utime(root/'session.token',None)
        return result
    # Reserve first, so a daily enrollment limit never loses a receipt.
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        path=Path(temp)
        result=app.reserve(path,mode='async')
        root.rename(root.with_name(root.name+'-'+secrets.token_hex(8)))
        root.mkdir(mode=0o700)
        (path/'session.token').replace(root/'session.token')
        return result
