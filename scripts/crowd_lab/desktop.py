"""Opt-in desktop protocol. Only LAB JSON lines go to the dashboard."""
import json
import os
import shutil
import sys
import threading

from benchmark import run
from profiles import LAB
from study import PLAN
from transfer import Nope

MODES = ('speed', 'controls', 'reference', 'all', 'pilot')


def event(name, **fields):
    print('LAB ' + json.dumps(dict(event=name, **fields), allow_nan=False), flush=True)


def watch_parent(cancel):
    # EOF also covers an unexpected parent exit. Never read credentials from stdin.
    try:
        os.read(0, 1)
    finally:
        cancel.set()


def execute(app, mode, install, check):
    root = app.FOLDER
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with app.locked():
        check()
        if mode in ('reference', 'all') and (root/'received.txt').exists():
            event('saved')
            return
        if mode == 'pilot':
            from full_client import available
            available()
            # Keep full updates and their enrollment separate from the reference receipt.
            root = root/'full-study'
            root.mkdir(mode=0o700, exist_ok=True)
        event('setup')
        exe = app.choose(app.WORK, install=install)
        if not exe:
            raise RuntimeError('No compatible environment')
        if shutil.disk_usage(app.WORK).free < (8 if mode == 'pilot' else 6)*2**30:
            raise RuntimeError('Insufficient space')
        check()
        if mode != 'speed':
            study = app.call('study')
            if study.get('assignment') != PLAN or study.get('beta4') != LAB:
                raise Nope('Study changed')
        event('download')
        app.prepare_windows(exe)
        app.verify_windows(app.WORK/'windows.bin')
        check()
        data = app.checkpoint()
        app.verify(data)
        check()

        def launch(dest, n, case, relay=None):
            check()
            event('stage', case=case, total=n)
            value = app.invoke(exe, data, dest, app.WORK/'cache', n,
                               check=check, case=case, relay=relay)
            check()
            if isinstance(value, dict) and value.get('status') == 'ok':
                event('result', case=case, speed=value['tok_s'], loss=value['ce'],
                      reserved=value['peak_mib']/1024)
            elif case == 'fla-matched' and isinstance(value, dict) and value.get('status') == 'unavailable':
                event('skipped', case=case, phase='unavailable')
            elif n in app.STEPS and app.complete(dest, n):
                row = json.loads((dest/'result.json').read_text('utf-8'))
                event('result', case=case, speed=(n-8)*8192/sum(row['seconds'][1:]),
                      loss=sum(row['ce'][8:])/(n-8), reserved=max(row['reserved'])/1024)
            return value

        if mode == 'speed':
            # Do not reuse stale calibration, register, or consume an online study slot.
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory(dir=root) as folder:
                run(Path(folder), None, launch, mode)
            event('done')
            return
        ticket, reply = app.reserve(root)
        if mode == 'pilot':
            from full_client import participate
            participate(root, ticket, launch, check, event)
            event('done')
            return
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
                event('exchange', lag=r['lag'], weight=r['weight'])
        elif reply['state'] in ('waiting', 'uploading'):
            event('upload')
            archive = app.package(root)
            check()
            reply = app.upload(ticket, archive)
            if reply['state'] not in ('queued','checking','awaiting_reference','complete'):
                raise Nope('Receipt missing')
            (root/'received.txt').write_text(reply['sha256'][:12], encoding='ascii')
        event('incomplete' if (root/'failure.json').exists() else 'done')


def main(app, args):
    if (len(args) != 3 or args[0] not in MODES or args[1] not in ('existing','install')
            or args[2] != 'consent-v1'):
        raise SystemExit(2)
    if os.name != 'nt':
        os.umask(0o077)
    os.environ['SENECA_DESKTOP'] = '1'
    cancel = threading.Event()
    threading.Thread(target=watch_parent, args=(cancel,), daemon=True).start()

    def check():
        if cancel.is_set():
            raise InterruptedError('Cancelled')

    try:
        execute(app, args[0], args[1] == 'install', check)
    except InterruptedError:
        event('cancelled')
        sys.exit(2)
    except Nope:
        event('unavailable')
        sys.exit(3)
    except Exception:
        event('failed')
        sys.exit(1)
