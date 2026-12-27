"""One foreground Async activation. No background enrollment or stored consent."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
import shutil
import sys
import threading
import time

import full_client as client
from online import save
from transfer import EnrollmentFull, Nope

MODES = ('pilot', 'pilot_direct', 'pilot_optimize')


def preference(work):
    import json
    try:
        path = work/'async-start.json'
        if path.stat().st_size <= 64:
            value = json.loads(path.read_text('ascii'))
            if value in MODES:
                return value
    except (OSError, ValueError):
        pass
    return 'pilot'


def remember(work, mode):
    if mode in MODES:
        try:
            save(work/'async-start.json', mode)
        except OSError:
            pass


def terminal_stop(stop):
    # Start reading only after the last interactive dependency prompt.
    if sys.stdin.isatty():
        print('Type S and press Enter to finish the current block and stop. Ctrl+C cancels now.',flush=True)
        def read():
            try:
                while True:
                    key = os.read(0, 1)
                    if not key:
                        return
                    if key.lower() == b's':
                        stop.set()
                        return
            except OSError:
                pass
        threading.Thread(target=read,daemon=True).start()


class Monitor:
    """Poll submitted blocks during GPU work. A slow receipt cannot delay a training step."""
    def __init__(self, cache, event, stop, executor):
        self.cache, self.event, self.stop, self.executor = cache, event, stop, executor
        self.plan = None
        self.tickets = {}
        self.future = None
        self.next_poll = 0
        self.cursor = 0
        self.announced = False
        self.last = None

    def stopping(self):
        if self.stop.is_set() and not self.announced:
            self.event('finishing')
            self.announced = True
        return self.stop.is_set()

    def begin(self, ticket):
        if ticket in self.tickets:
            raise Nope('Duplicate session')
        self.ticket = ticket
        self.tickets[ticket] = ''
        self.event('session', session=len(self.tickets), steps=0, total=client.SPEC['turns'])

    def block(self, turn, case):
        remaining = client.SPEC['turns'] - turn
        estimate = self.cache.seconds(case)
        self.event('session', session=len(self.tickets), steps=turn, total=client.SPEC['turns'],
                   eta=math.ceil(estimate*remaining) if estimate else None, case=case)

    def submitted(self, count):
        self.tickets[self.ticket] = self.tickets[self.ticket].ljust(count,'P')
        self.report()
        self.next_poll = 0
        self.tick()

    def report(self):
        phases = ''.join(self.tickets.values())
        if phases and phases != self.last:
            self.last = phases
            self.event('verification', phase=phases[-30:], total=len(phases),
                       accepted=phases.count('A'), rejected=phases.count('R'),
                       pending=phases.count('P'), failed=phases.count('F'),
                       **(dict(matched=phases.count('V'),disputed=phases.count('D'))
                          if 'V' in phases or 'D' in phases else {}))

    def collect(self):
        ticket, count, future = self.future
        self.future = None
        try:
            snapshot = future.result()
        except (OSError,ValueError,TypeError,KeyError,AttributeError,Nope):
            self.event('checks_unavailable')
            return
        self.tickets[ticket] = snapshot['phase'] + self.tickets[ticket][count:]
        self.report()

    def tick(self):
        self.stopping()
        if self.future and self.future[2].done():
            self.collect()
        if self.future or time.monotonic() < self.next_poll:
            return
        pending = [k for k,v in self.tickets.items() if 'P' in v]
        if pending:
            ticket = pending[self.cursor % len(pending)]
            self.cursor += 1
            count = len(self.tickets[ticket])
            self.future = ticket, count, self.executor.submit(client.read_checks, ticket, count=count)
            self.next_poll = time.monotonic()+25

    def finish(self):
        # Only the read-only status call can still be outstanding. Never await a verifier.
        if self.future:
            self.collect()
        self.report()


def run(app, root, launch, check, event, cache, mode, repeat, stop):
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='lab-receipt') as executor:
        watch = Monitor(cache,event,stop,executor)

        def poll():
            check()
            watch.tick()

        def watched_launch(*args, **kwargs):
            kwargs.setdefault('progress_check',poll)
            return launch(*args, **kwargs)

        # A peer opt-in never changes the next activation's preference.
        if not getattr(cache,'peer_backend',None):
            remember(app.WORK,mode)
        details = {}
        while True:
            poll()
            if watch.stopping():
                result = 'paused'
                break
            try:
                if watch.tickets:
                    if getattr(cache,'peer_backend',None):
                        client.available(peer=True)
                    else:
                        client.available()
                    if shutil.disk_usage(app.WORK).free < 14*2**30:
                        raise Nope('Insufficient space for another Async session')
                    poll()
                    if watch.stopping():
                        result = 'paused'
                        break
                ticket, _ = client.reserve(app,root)
                watch.begin(ticket)
                complete = client.participate(root,ticket,watched_launch,poll,event,cache=cache,
                    tune_memory=mode=='pilot_optimize',direct=mode=='pilot_direct',monitor=watch)
            except EnrollmentFull as exc:
                result = 'enrollment_limit'
                details = exc.details
                break
            if not complete or watch.stopping():
                result = 'paused'
                break
            if not repeat:
                result = 'done'
                break
        watch.finish()
        event(result, **details)
