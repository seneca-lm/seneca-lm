"""Bounded Async downloads. Only ordered, verified bytes enter a training folder."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
import http.client
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from urllib.parse import urlsplit
import urllib.request

from protocol import sha
from transfer import NoRedirect, Nope

WORKERS = 4
CACHE_BYTES = 4 * 1024**3


class Progress:
    """One writer counts actual completed bytes, including skips but excluding them from throughput."""
    def __init__(self, items, event):
        self.event = event
        self.count = len(items)
        self.total = sum(i['size'] for i in items)
        self.index = self.base = self.moved = 0
        self.started = self.last = None

    def report(self, offset, delta=0):
        self.moved += delta
        now = time.monotonic()
        if self.started is None:
            self.started = now
        if self.last is not None and delta and now-self.last < .25 and self.base+offset < self.total:
            return
        self.last = now
        elapsed = now-self.started
        self.event('transfer', phase='updates', received=self.base+offset, size=self.total,
                   bps=round(self.moved/elapsed) if elapsed >= .05 else 0,
                   index=self.index, count=self.count)


def mirror_part(url, pos, length, size):
    # A fresh request never inherits the SENECA ticket or a local HF token.
    if not isinstance(url, str) or not url.isascii() or len(url) > 7500:
        raise Nope('Invalid mirror')
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or not re.fullmatch(
            r'(?:cdn-lfs(?:-[a-z0-9-]+)?|cas-bridge\.xethub|us\.aws\.cdn)\.hf\.co', parsed.netloc):
        raise Nope('Invalid mirror')
    end = pos+length-1
    req = urllib.request.Request(url, headers={'Range': f'bytes={pos}-{end}', 'Accept-Encoding': 'identity'})
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=15) as response:
        if (response.status != 206 or response.headers.get('Content-Range') != f'bytes {pos}-{end}/{size}'
                or response.headers.get('Content-Encoding', 'identity') != 'identity'):
            raise Nope('Invalid mirror range')
        data = response.read(length+1)
        if len(data) != length:
            raise Nope('Incomplete mirror range')
        return data


def write_parts(f, size, part, check, source, url, progress):
    # Limit both in-flight data and out-of-order results to four parts. Only the
    # caller touches the file or polls the receipt, stop and budget controls.
    disabled = threading.Event()

    def read(pos):
        length = min(part, size-pos)
        if url and not disabled.is_set():
            try:
                return mirror_part(url, pos, length, size)
            except (OSError, ValueError, RuntimeError, EOFError, http.client.HTTPException):
                disabled.set()
        return source(pos, length)

    positions = iter(range(f.tell(), size, part))
    pending = deque()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while True:
            check()
            while len(pending) < WORKERS:
                pos = next(positions, None)
                if pos is None:
                    break
                pending.append(pool.submit(read, pos))
            if not pending:
                return
            while not pending[0].done():
                wait([pending[0]], timeout=.2)
                check()
            data = pending.popleft().result()
            if len(data) != min(part, size-f.tell()):
                raise Nope('Incomplete update part')
            f.write(data)
            progress.report(f.tell(), len(data))


def valid(path, size, digest):
    return (not path.is_symlink() and path.is_file() and path.stat().st_size == size
            and sha(path) == digest)


def reuse(cache, dest, digest, size):
    if not cache or cache.is_symlink():
        return False
    source = cache/digest
    try:
        if not valid(source, size, digest):
            source.unlink(missing_ok=True)
            return False
        # The worker copies its own inputs and never edits the cache.
        try:
            os.link(source, dest)
        except OSError:
            shutil.copyfile(source, dest)
        dest.touch()
        return True
    except OSError:
        dest.unlink(missing_ok=True)
        return False


def remember(cache, dest, digest, size):
    if not cache or cache.is_symlink():
        return
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        entries = [p for p in cache.iterdir() if re.fullmatch('[a-f0-9]{64}', p.name)
                   and p.is_file() and not p.is_symlink() and p.name != digest]
        used = sum(p.stat().st_size for p in entries)
        for old in sorted(entries, key=lambda p: p.stat().st_mtime):
            if used+size <= CACHE_BYTES:
                break
            used -= old.stat().st_size
            old.unlink()
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            new = Path(tmp)/'verified'
            try:
                os.link(dest, new)
            except OSError:
                shutil.copyfile(dest, new)
            new.replace(cache/digest)
    except OSError:
        pass  # The cache is optional even on filesystems without hard links.


def fetch(dest, item, part, check, source, link, cache, progress):
    digest, size = item['sha'], item['size']
    if not re.fullmatch('[a-f0-9]{64}', digest):
        raise Nope('Invalid update digest')
    check()
    progress.index += 1
    tmp = dest.with_suffix('.partial')
    marker = dest.with_suffix('.digest')
    if not valid(dest, size, digest):
        dest.unlink(missing_ok=True)
        if not reuse(cache, dest, digest, size):
            if (not marker.exists() or marker.read_text('ascii') != digest or
                    (tmp.exists() and tmp.stat().st_size > size)):
                tmp.unlink(missing_ok=True)
                marker.write_text(digest, 'ascii')
            offset = tmp.stat().st_size//part*part if tmp.exists() else 0
            url = link()
            for attempt in range(2):
                progress.report(offset)
                with tmp.open('r+b' if tmp.exists() else 'wb') as f:
                    f.truncate(offset)
                    f.seek(offset)
                    write_parts(f, size, part, check, source, url, progress)
                check()
                if valid(tmp, size, digest):
                    tmp.replace(dest)
                    break
                tmp.unlink(missing_ok=True)
                if attempt or not (url or offset):
                    raise Nope('Wrong update digest')
                # A bad mirror or damaged resume must not taint the origin retry.
                url, offset = None, 0
            remember(cache, dest, digest, size)
    tmp.unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    progress.report(size)
    progress.base += size
