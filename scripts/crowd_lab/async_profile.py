"""Remember a verified profile and timing for this device and runtime only."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

from online import save
from profiles import LAB, PROBES, TRIAL, FP32, precision
from protocol import RELEASE, REV
from setup_env import selected_device
from transfer import Nope
from lab_attention import requested


class EncodeFailed(Nope):
    """The GPU finished training but no valid packet was produced."""


class ProfileFailed(Nope):
    """Local setup failed before a valid update could be uploaded."""

    def __init__(self, message, status=None):
        super().__init__(message)
        # Never pass exception text, paths or stdout to a desktop/Web UI.
        self.reason = status if status in ('oom','low_budget','grad_error','kernel_fallback',
            'runtime_exit','identity_unavailable','dependency','time_limit','retry_memory') else None


class ProfileCache:
    def __init__(self, work, exe):
        device, memory, self.fla = selected_device(exe)
        # Only a coarse capability tier may leave the device in peer mode.
        self.memory_tier = ('small' if memory<12*1024 else 'medium' if memory<20*1024
                            else 'large') if memory else None
        cap = os.getenv('SENECA_DESKTOP_CAP') if os.getenv('SENECA_DESKTOP') == '1' else None
        self.small = memory < 15 * 1024 or (cap is not None and float(cap) < 13.13)
        key = ['async-bf16-v1', RELEASE, REV, LAB['profile'], device, memory, self.fla, cap]
        if requested():
            key.append('cudnn')
        self.key = sha256(json.dumps(key).encode()).hexdigest() if device else None
        self.file = work/'async-profiles'/f'{self.key}.json'

    single = None
    compare = False

    def configure(self, single):
        if single and single not in FP32:
            raise ProfileFailed('Unknown FP32 profile')
        self.single = single
        self.compare = self.fla and not single
        if single and self.key:
            self.key = sha256((self.key+single).encode()).hexdigest()
            self.file = self.file.with_name(self.key+'.json')

    def valid(self, case):
        if self.single:
            return case==self.single
        return (case in PROBES and case != 'torch-production'
                and (self.fla or case.startswith('torch-')))

    def read(self):
        if self.key:
            try:
                if self.file.stat().st_size <= 256:
                    record = json.loads(self.file.read_text('ascii'))
                    if (isinstance(record, dict) and record.get('key') == self.key
                            and self.valid(record.get('profile'))):
                        return record['profile']
            except (OSError, ValueError, RecursionError):
                pass

    def remember(self, case):
        if self.key and self.valid(case):
            try:
                self.file.parent.mkdir(mode=0o700, exist_ok=True)
                save(self.file, dict(key=self.key, profile=case))
            except OSError:
                print('Unable to save the local Async profile.', flush=True)

    def forget(self):
        if self.key:
            try:
                self.file.unlink(missing_ok=True)
                self.file.with_suffix('.timing.json').unlink(missing_ok=True)
                self.file.with_suffix('.adam.json').unlink(missing_ok=True)
            except OSError:
                print('Unable to clear the local Async profile.', flush=True)

    def use_host_adam(self, case):
        """Only for the same device, runtime, precision and successful 40-step plan."""
        if self.key and self.valid(case) and case not in ('torch-cpu','torch-mps'):
            try:
                path = self.file.with_suffix('.adam.json')
                return (path.stat().st_size <= 256 and
                        json.loads(path.read_text('ascii')) == dict(key=self.key, profile=case))
            except (OSError,ValueError,RecursionError):
                pass
        return False

    def host_adam(self, case, enabled):
        if self.key and self.valid(case) and case not in ('torch-cpu','torch-mps'):
            path = self.file.with_suffix('.adam.json')
            try:
                if enabled:
                    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                    save(path,dict(key=self.key, profile=case))
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                print('Unable to update the local Async optimizer setting.',flush=True)

    def seconds(self, case):
        """A separate local estimate for a full block on this exact configuration."""
        if self.key and self.valid(case):
            try:
                path = self.file.with_suffix('.timing.json')
                if path.stat().st_size <= 256:
                    row = json.loads(path.read_text('ascii'))
                    value = row['seconds']
                    if (row['profile'] == case and row['key'] == self.key
                            and type(value) in (float, int) and 0 < value <= 10800):
                        return value
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                pass

    def measure(self, case, seconds):
        if self.key and self.valid(case) and 0 < seconds <= 10800:
            previous = self.seconds(case)
            if previous:
                seconds = (previous + seconds) / 2
            try:
                self.file.parent.mkdir(mode=0o700, exist_ok=True)
                save(self.file.with_suffix('.timing.json'),
                     dict(key=self.key, profile=case, seconds=round(seconds, 3)))
            except OSError:
                pass

    def quick(self, path, launch, check, *, direct=False):
        check()
        case = self.read()
        if case:
            print('Async | Reusing local profile', case, flush=True)
            return case
        if self.single:
            # There is no alternative kernel on CPU, MPS or an FP32-only accelerator.
            print('Async | Using',self.single,flush=True)
            return self.single
        kernel = 'fla' if self.fla else 'torch'
        case = kernel + ('-lean' if self.small else '-tuned')
        if direct:
            print('Async | Starting directly with', case, flush=True)
            return case
        if self.compare:
            candidates = [case,case.replace('fla-', 'torch-')]
            speeds = {}
            failure = None
            for candidate in candidates:
                check()
                try:
                    speeds[candidate] = self.measure_candidate(path,launch,check,candidate)
                except ProfileFailed as exc:
                    failure = exc
                    continue
            if not speeds:
                raise failure
            case = max(speeds, key=speeds.get)
            print('Async | Fastest measured profile',case,round(speeds[case]),'tok/s',flush=True)
        else:
            self.measure_candidate(path,launch,check,case)
        self.remember(case)
        return case

    def measure_candidate(self,path,launch,check,case):
        kernel = case.split('-')[0]
        print('Async | Local compatibility check', case, flush=True)
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path) as temp:
            trial = launch(Path(temp), TRIAL, case)
            check()
        if (trial.get('status') != 'ok' or trial.get('steps') != TRIAL
                or trial.get('kernel') != kernel or trial.get('precision') != precision(case)
                or not math.isfinite(trial.get('ce', math.nan))
                or not math.isfinite(trial.get('tok_s', math.nan)) or trial['tok_s'] <= 0
                or trial.get('peak_mib',0)>trial.get('budget_mib',math.inf)):
            print('Compatibility check failed. Reopen Async and select performance optimization.', flush=True)
            raise ProfileFailed('No working BF16 profile',trial.get('status'))
        return trial['tok_s']
