"""Opt-in desktop protocol. Only LAB JSON lines go to the dashboard."""
import json
import os
import shutil
import sys
import threading
import queue
import math
import re
import tempfile
from pathlib import Path

from benchmark import run
from profiles import LAB
from study import PLAN
from transfer import EnrollmentFull, Nope, PeerUnavailable

MODES = ('speed', 'controls', 'reference', 'all', 'pilot', 'pilot_direct', 'pilot_optimize', 'pilot_peer')


def event(name, **fields):
    print('LAB ' + json.dumps(dict(event=name, **fields), allow_nan=False), flush=True)


def watch_parent(cancel, replies=None, stop=None):
    # Finish requests are independent of the one-shot setup choice. EOF always cancels.
    try:
        while True:
            choice = os.read(0, 1)
            if replies is not None and choice in (b'y', b'n'):
                replies.put(choice)
                replies = None
            elif stop is not None and choice == b's':
                stop.set()
            else:
                break
    finally:
        cancel.set()


def ask(replies, check, fallback, minimum):
    event('offer', phase='torch' if fallback else 'required', space=minimum)
    while True:
        check()
        try:
            answer = replies.get(timeout=.25)
        except queue.Empty:
            continue
        check()
        if answer == b'y':
            event('installing')
            return True
        if not fallback:
            raise InterruptedError
        event('torch_only')
        return False


def show_checks(app, root):
    # A receipt is read-only. Never join or start another GPU run to refresh it.
    try:
        ticket = (root/'session.token').read_text('ascii').strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{43}',ticket):
            raise ValueError
        rows = app.call('receipt',ticket).get('replays',[])
        if not isinstance(rows,list) or len(rows)>LAB['exchanges']:
            raise ValueError
        done = [r for r in rows if r['state']=='checked']
        values = [float(r['cosine']) for r in done]
        if not all(math.isfinite(v) and -1<=v<=1 for v in values):
            raise ValueError
        event('checks', total=LAB['exchanges'], steps=len(done),
              pending=sum(r['state'] in ('waiting','running') for r in rows),
              failed=sum(r['state']=='failed' for r in rows),
              cosine=min(values,default=None))
    except (OSError,ValueError,TypeError,KeyError,AttributeError,Nope):
        event('checks_unavailable')


def execute(app, mode, install, check, display=None, *, repeat=False, stop=None, peer=False, target=None):
    notify = display or event
    if mode=='pilot_peer':
        peer=True
        mode='pilot_direct'
    startup = mode
    if mode in ('pilot_optimize','pilot_direct'):
        mode = 'pilot'
    if repeat and mode!='pilot':
        raise ValueError('Continuous mode requires Async')
    root = app.FOLDER
    if mode in ('pilot','pilot_receipt','controls','receipt') and hasattr(app,'shared_folder'):
        root = app.shared_folder()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with app.locked():
        check()
        if mode=='pilot_receipt':
            from full_client import show_receipt,study_folder
            show_receipt(study_folder(root,False),notify)
            notify('done')
            return
        if mode in ('controls','receipt'):
            root = root/'desktop-async'
            root.mkdir(mode=0o700,exist_ok=True)
            if mode=='receipt':
                show_checks(app,root)
                notify('done')
                return
        if mode in ('reference', 'all') and (root/'received.txt').exists():
            notify('saved')
            return
        if mode == 'pilot':
            from full_client import available,study_folder
            study = available(peer=True) if peer else available()
            # Keep full updates and their enrollment separate from the reference receipt.
            root = study_folder(root,True,peer=peer)
            root.mkdir(mode=0o700, exist_ok=True)
        notify('setup')
        # A non-default device requires an explicit launcher or client choice.
        if mode=='pilot' and target:
            from setup_env import choose_async
            exe = choose_async(app.WORK,target,install=install)
            if exe:
                from setup_env import async_profile
                single = async_profile(exe)
                if single and single not in (study or {}).get('fp32', []):
                    raise Nope('This Async pilot does not accept the selected FP32 profile.')
        else:
            exe = app.choose(app.WORK, install=install)
        if not exe:
            notify('no_runtime')
            return
        if shutil.disk_usage(app.WORK).free < (14 if mode == 'pilot' else 6)*2**30:
            raise RuntimeError('Insufficient space')
        check()
        if mode != 'speed':
            study = app.call('study')
            if study.get('assignment') != PLAN or study.get('beta4') != LAB:
                raise Nope('Study changed')
        notify('download')
        app.prepare_windows(exe)
        app.verify_windows(app.WORK/'windows.bin')
        check()
        data = app.checkpoint()
        app.verify(data)
        check()

        def launch(dest, n, case, relay=None, *, tuning=None, extra=None, retry=False, progress_check=None, host_adam=False):
            check()
            detail={}
            options={}
            if host_adam:
                options=dict(extra={'SENECA_ASYNC_HOST_ADAM':'1'})
                detail['phase']='host_saved' if host_adam=='saved' else 'host_adam'
            elif tuning is not None:
                options=dict(tuning=tuning,extra=extra)
                detail['phase']=('tuned' if relay is not None else
                                 'baseline' if tuning['mode']=='baseline' else 'candidate')
            elif retry:
                detail['phase']='fallback'
                if case=='torch-mps':
                    options=dict(extra={'SENECA_MPS_SAFE':'1'})
            notify('stage', case=case, total=n, **detail)
            value = app.invoke(exe, data, dest, app.WORK/'cache', n,
                               check=progress_check or check, case=case, relay=relay, **options)
            check()
            try:
                active=json.loads((dest/'attention.json').read_text('ascii'))
                detail.update(attention=active['attention'], fallback=active['fallback'])
            except (OSError,ValueError,TypeError,KeyError):
                pass
            if isinstance(value, dict) and value.get('status') == 'ok':
                notify('result', case=case, speed=value['tok_s'], loss=value['ce'],
                      reserved=value['peak_mib']/1024, **detail)
            elif case == 'fla-matched' and isinstance(value, dict) and value.get('status') == 'unavailable':
                notify('skipped', case=case, phase='unavailable')
            elif n in app.STEPS and app.complete(dest, n):
                row = json.loads((dest/'result.json').read_text('utf-8'))
                notify('result', case=case, total=n, speed=(n-8)*8192/sum(row['seconds'][1:]),
                      loss=sum(row['ce'][8:])/(n-8), reserved=max(row['reserved'])/1024, **detail)
            return value

        if mode == 'speed':
            from async_profile import ProfileCache
            # Do not reuse stale calibration, register, or consume an online study slot.
            with tempfile.TemporaryDirectory(dir=root) as folder:
                selected = run(Path(folder), None, launch, mode, cache=ProfileCache(app.WORK, exe))
                notify('recommended', case=selected)
            notify('done')
            return
        if mode=='controls' and (root/'finished').is_file():
            # Keep the previous ticket available if setup, consent or joining fails.
            with tempfile.TemporaryDirectory(dir=root.parent) as temp:
                ticket, reply = app.reserve(Path(temp))
                prev = root.parent/'desktop-async.previous'
                if (prev/'finished').is_file() and not prev.is_symlink():
                    shutil.rmtree(prev)
                root.rename(prev)
                root.mkdir(mode=0o700)
                (Path(temp)/'session.token').replace(root/'session.token')
        elif mode == 'pilot':
            import async_run
            from async_profile import ProfileCache
            if stop is None:
                stop = threading.Event()
                if display is getattr(app,'async_status',None) and display is not None:
                    async_run.terminal_stop(stop)
            cache=ProfileCache(app.WORK,exe)
            if target:
                from setup_env import async_profile
                cache.configure(async_profile(exe))
            if peer:
                from setup_env import selected_backend
                # Only the standalone peer prompt includes progress sharing.
                cache.share_pace=bool(target)
                cache.peer_backend=selected_backend(exe)
                if cache.peer_backend not in ('CUDA','ROCM','CPU','MPS') or not cache.memory_tier:
                    raise Nope('No supported peer backend detected.')
            async_run.run(app,root,launch,check,notify,cache,startup,repeat,stop)
            return
        else:
            ticket, reply = app.reserve(root)
        if reply['state'] == 'invalid':
            raise Nope('Invalid submission')
        if reply['state'] == 'waiting' and not (root/'failure.json').exists():
            if mode == 'controls' or not all(app.complete(root/str(n), n) for n in app.STEPS):
                run(root, ticket, launch, mode)
        check()
        if mode == 'controls':
            for turn in range(LAB['exchanges']):
                path = root/f'exchange-{turn}'/'exchange.json'
                if not path.exists():
                    raise Nope('No completed control exchange')
                r = json.loads(path.read_text('ascii'))
                notify('exchange', lag=r['lag'], weight=r['weight'], steps=turn+1,
                      total=LAB['exchanges'], loss=r.get('ce',{}).get('after'))
            (root/'finished').touch()
            show_checks(app,root)
        elif reply['state'] in ('waiting', 'uploading'):
            notify('upload')
            archive = app.package(root)
            check()
            reply = app.upload(ticket, archive)
            if reply['state'] not in ('queued','checking','awaiting_reference','complete'):
                raise Nope('Receipt missing')
            (root/'received.txt').write_text(reply['sha256'][:12], encoding='ascii')
        notify('incomplete' if (root/'failure.json').exists() else 'done')


def main(app, args):
    from async_profile import EncodeFailed, ProfileFailed
    from setup_env import TritonFailed
    if (len(args) != 3 or args[0] not in (*MODES,'receipt','pilot_receipt') or args[1] not in ('existing','install','ask')
            or (args[2] != 'consent-v1' and not (args[2]=='repeat-v1' and
                args[0] in ('pilot','pilot_direct','pilot_optimize','pilot_peer')))):
        raise SystemExit(2)
    if os.name != 'nt':
        os.umask(0o077)
    os.environ['SENECA_DESKTOP'] = '1'
    cancel = threading.Event()
    stop = threading.Event()
    replies = queue.Queue()
    threading.Thread(target=watch_parent, args=(cancel,replies,stop), daemon=True).start()

    def check():
        if cancel.is_set():
            raise InterruptedError('Cancelled')

    def failed(phase, **detail):
        # A failed Quick check loses its temporary log at cleanup. Retain the
        # fixed diagnostic locally without copying raw logs to the UI or uploads.
        from online import save
        try:
            save(app.WORK/'last-failure.json', dict(mode=args[0],phase=phase,**detail))
        except OSError:
            pass
        event('block_failed',phase=phase,**detail)

    try:
        install = args[1]=='install'
        if args[1]=='ask':
            def install(fallback, minimum):
                return ask(replies,check,fallback,minimum)
        execute(app, args[0], install, check, repeat=args[2]=='repeat-v1',stop=stop)
    except InterruptedError:
        event('cancelled')
        sys.exit(2)
    except EncodeFailed:
        event('encode_failed')
        sys.exit(3)
    except TritonFailed:
        # 4.62 already understands kernel_fallback. Newer clients can also
        # explain why the test stopped before downloading anything.
        failed('kernel_fallback',case='triton_driver')
        sys.exit(3)
    except ProfileFailed as exc:
        if exc.reason:
            failed(exc.reason)
        else:
            event('profile_failed')
        sys.exit(3)
    except EnrollmentFull as exc:
        event('enrollment_limit', **exc.details)
        sys.exit(3)
    except PeerUnavailable:
        event('peer_unavailable')
        sys.exit(3)
    except Nope:
        event('unavailable')
        sys.exit(3)
    except Exception:
        event('failed')
        sys.exit(1)
