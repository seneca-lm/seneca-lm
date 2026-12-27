"""Terminal output only. No metrics from this module are added to study returns."""
import json
import math
import os
import shutil
import sys
from pathlib import Path

from protocol import RUN, STEPS
from study import PLAN

WINDOW = PLAN['accumulation']
TOKENS = PLAN['context'] * PLAN['batch']
PREFIX = 'SENECA_LIVE '
PHASES = {'startup': 'Preparing GPU', 'model': 'Loading model', 'compile': 'Compiling kernels',
          'optimizer': 'Preparing optimizer', 'encode': 'Encoding update', 'exchange': 'Checking shared update',
          'forward_backward': 'Starting training'}


def clock(seconds):
    m, s = divmod(max(0, round(seconds)), 60)
    if m >= 60:
        return f'{m//60}:{m%60:02d}:{s:02d}'
    return f'{m:02d}:{s:02d}'


def rate(steps, windows, partial=0.0):
    """Last four complete windows plus any new steps, dropping warm-up when possible."""
    first = max(1 if steps > WINDOW else 0, len(windows) - 4)
    measured = steps - first * WINDOW
    seconds = sum(windows[first:]) + partial
    if measured > 0 and seconds > 0:
        return measured * TOKENS / seconds
    return None


def publish(phase, steps, reserved, speed=None, loss=None, **attention):
    """One bounded record in the local worker log, independent of failure.json."""
    if loss is not None and not math.isfinite(loss):
        loss = None
    print(PREFIX + json.dumps(dict(phase=phase, steps=steps, reserved=reserved,
                                   speed=speed, loss=loss, **attention), allow_nan=False), flush=True)


class LiveView:
    def __init__(self, total, stream=None):
        self.total = total
        self.memory_label = 'VRAM'
        self.stream = sys.stdout if stream is None else stream
        self.tty = self.stream.isatty()
        self.offset = 0
        self.phase = 'startup'
        self.last = -100
        self.details = []
        self.frame = None
        self.prior_width = 0
        self.following = sum(n for n in STEPS if n > total) if total in STEPS else 0

    def clear(self):
        if self.prior_width:
            print('\r' + ' ' * self.prior_width + '\r', end='', file=self.stream, flush=True)
            self.prior_width = 0

    def _read(self, path):
        # The child writes to a file, never to a pipe that might block training.
        with path.open('rb') as f:
            f.seek(self.offset)
            for raw in f:
                if not raw.endswith(b'\n'):
                    break
                self.offset += len(raw)
                if (raw.startswith(b'GPU ') and b'DeltaNet ' in raw) or raw.startswith(b'Plan serial='):
                    self.details.append(raw.decode('ascii', 'replace').strip())
                if raw.startswith(PREFIX.encode()):
                    record = json.loads(raw[len(PREFIX):])
                    self.phase = record['phase']
                    self.frame = record

    def line(self, elapsed, width):
        frame = self.frame or {}
        vram = frame.get('reserved')
        memory = f'{vram:.2f}' if vram is not None else '--'
        if self.phase in PHASES:
            label = 'Preparing CPU' if self.phase=='startup' and self.memory_label=='RAM' else PHASES[self.phase]
            text = f'{label}   {clock(elapsed)} elapsed'
            if vram is not None and self.phase != 'encode':
                text += f'   {self.memory_label} {memory} GiB'
            return text
        steps = frame['steps']
        speed = frame.get('speed')
        loss = frame.get('loss')
        ce = f'{loss:.4f}' if loss is not None else '--'
        tps = f'{speed:,.0f}' if speed else '--'
        # ETA covers remaining training in this stage and any subsequent stage.
        remaining = self.total - steps + self.following
        eta = 'warm-up' if steps <= WINDOW else '--'
        if self.total==WINDOW and speed and steps>0:
            eta='~'+clock(remaining*TOKENS/speed)
        if steps > WINDOW and speed and remaining > 0:
            eta = '~' + clock(remaining * TOKENS / speed)
        if steps >= self.total and not remaining:
            eta = 'done'
        text = f'{steps:3}/{self.total}   {tps} tok/s   {self.memory_label} {memory} GiB   Loss {ce}   ETA {eta}'
        if len(text) > width:
            text = f'{steps}/{self.total} {tps} t/s {memory}GiB CE {ce} ETA {eta}'
        kernel = frame.get('attention')
        if kernel:
            text += '   Attention ' + ('cuDNN' if kernel=='cudnn' else kernel)
            if frame.get('fallback'):
                text += ' (fallback)'
        return text

    def refresh(self, path, elapsed, final=False):
        before = self.phase
        previous = (self.frame or {}).get('attention')
        try:
            self._read(path)
            if self.details:
                self.clear()
                print(*self.details, sep='\n', file=self.stream, flush=True)
                self.details.clear()
            if (not self.tty and before == self.phase and not final and elapsed-self.last < 10
                    and previous == (self.frame or {}).get('attention')):
                return
            self.last = elapsed
            if os.environ.get('SENECA_DESKTOP') == '1' and self.frame:
                print('LAB ' + json.dumps(dict(event='progress', total=self.total,
                      **self.frame), allow_nan=False), flush=True)
            width = max(1, shutil.get_terminal_size().columns-1) if self.tty else 120
            line = self.line(elapsed, width)
            if self.tty and width >= len(line) and not final:
                print('\r'+line.ljust(min(width,self.prior_width)), file=self.stream, end='', flush=True)
                self.prior_width = len(line)
            else:
                self.clear()
                print(line, file=self.stream, flush=True)
        except (OSError, ValueError, KeyError, TypeError):
            # A locked log or a partial line must never abort a benchmark.
            return


def summary(folder):
    """Read only the saved stage measurements, including compatible beta 2 runs."""
    rows = []
    folder = Path(folder)
    for n in STEPS:
        try:
            r = json.loads((folder/str(n)/'result.json').read_text('utf-8'))
            if (r['status'], r['run'], r['n']) != ('ok', RUN, n):
                continue
            times = r['seconds']
            if len(times) != n//WINDOW or len(r['ce']) != n or len(r['reserved']) != len(times):
                continue
            speed = (n-WINDOW)*TOKENS/sum(times[1:])
            loss = sum(r['ce'][WINDOW:])/(n-WINDOW)
            peak = max(r['reserved'])/1024
            rows.append(f'{n:>5}   {speed:>8,.0f} tok/s   {peak:>5.2f} GiB   {loss:.4f}   {clock(sum(times)):>8}')
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            continue
    try:
        failure = json.loads((folder/'failure.json').read_text('ascii'))
        if failure['run'] == RUN:
            rows.append(f"Stopped at {failure['steps']}/{failure['n']} during "
                        f"{failure['phase']} ({failure['status']}).")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not rows:
        return ''
    return '\n'.join(['SENECA  |  Local results',
                      'Steps            Speed   Peak VRAM     Loss       Time', *rows,
                      'Speed and loss exclude the first 8 steps. Time includes warm-up.'])
