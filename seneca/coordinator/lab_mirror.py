"""Relay verified Async bytes to a private HF dataset. Never mirror the inbox or its metadata."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from urllib.parse import parse_qs, urlsplit

from seneca.full_wire import BASE, LIMIT, LONG, SNAP_BYTES


def valid_url(url, margin=120):
    if not isinstance(url, str) or not url.isascii() or len(url) > 7500:
        return False
    parsed = urlsplit(url)
    return (parsed.scheme == 'https' and
            re.fullmatch(r'(?:cdn-lfs(?:-[a-z0-9-]+)?|cas-bridge\.xethub|us\.aws\.cdn)\.hf\.co', parsed.netloc)
            and int(parse_qs(parsed.query).get('Expires', ['0'])[0]) > time.time() + margin)


def lookup(home, digest, size, margin=120):
    """Web process reads an expiring capability for one authorised object only."""
    if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest):
        return None
    try:
        record = json.loads((home/'async-cdn'/(digest+'.json')).read_bytes())
        if record['size'] == size and valid_url(record['url'], margin):
            return record['url']
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def verified_objects(db):
    # A worker can be preparing a snapshot while other packets are accepted.
    # Only committed, cross-checked objects have a path into the mirror.
    for version, digest in db.execute('SELECT version,sha FROM snapshots ORDER BY version DESC'):
        if 0 < version < LONG['versions'] and version % LONG['interval'] == 0:
            yield 'snapshot', version, digest, SNAP_BYTES
    for version, digest, size in db.execute(
            "SELECT version,sha,size FROM turns WHERE state='accepted' AND version>0 ORDER BY version DESC"):
        if version < LONG['versions'] and version % LONG['interval'] and BASE < size <= LIMIT:
            yield 'packet', version, digest, size


def materialize(db, home, item, temp):
    kind, version, digest, size = item
    if kind == 'snapshot':
        source = home/f'async-{version}.bf16'
    else:
        source = temp/'packet.bin'
        with source.open('xb') as f:
            for pos, part in db.execute(
                    "SELECT parts.pos,data FROM turns JOIN parts USING(id) "
                    "WHERE version=? AND state='accepted' AND sha=? ORDER BY parts.pos", (version, digest)):
                if f.tell() != pos or pos + len(part) > size:
                    raise ValueError('Invalid packet offsets')
                f.write(part)
    if source.is_symlink() or source.stat().st_size != size:
        raise ValueError('Invalid object size')
    sha = hashlib.sha256()
    with source.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError('Invalid local object digest')
    return source


def mirror(home, repo):
    # Only this separate operator process needs HF credentials. No HF token
    # or link is included in release assets, client logs, or the study API.
    from huggingface_hub import HfApi, get_token, hf_hub_url
    import requests

    api = HfApi(endpoint='https://huggingface.co')
    info = api.dataset_info(repo)
    if not info.private or info.id != repo or not get_token():
        raise ValueError('Expected an authenticated private dataset')
    existing = {s.rfilename for s in info.siblings}
    dest = home/'async-cdn'
    dest.mkdir(mode=0o700, exist_ok=True)
    failed = 0
    with closing(sqlite3.connect((home/'full-v3.sqlite3').as_uri()+'?mode=ro', uri=True, timeout=10)) as db:
        for item in list(verified_objects(db)):
            kind, version, digest, size = item
            if lookup(home, digest, size, margin=900):
                continue
            try:
                if not re.fullmatch('[a-f0-9]{64}', digest):
                    raise ValueError('Invalid digest')
                name = 'objects/'+digest+'.bin'
                with tempfile.TemporaryDirectory(dir=dest) as tmp:
                    if name not in existing:
                        source = materialize(db, home, item, Path(tmp))
                        if not api.dataset_info(repo).private:
                            raise ValueError('Dataset privacy changed')
                        api.upload_file(path_or_fileobj=source, path_in_repo=name, repo_id=repo,
                                        repo_type='dataset', commit_message='Add verified Async object')
                        existing.add(name)
                    resolve = hf_hub_url(repo, name, repo_type='dataset', endpoint=api.endpoint)
                    with requests.head(resolve, headers={'Authorization':'Bearer '+get_token()},
                                       allow_redirects=False, timeout=15) as response:
                        url = response.headers.get('Location')
                        if (response.status_code != 302 or not valid_url(url)
                                or response.headers.get('X-Linked-Etag', '').strip('"') != digest
                                or response.headers.get('X-Linked-Size') != str(size)):
                            raise ValueError('Unverified HF object')
                    staged = Path(tmp)/'link'
                    staged.write_text(json.dumps(dict(size=size, url=url)), encoding='ascii')
                    staged.chmod(0o600)
                    staged.replace(dest/(digest+'.json'))
                print(kind, version, 'ready', size, flush=True)
            except Exception as exc:
                # The underlying HTTP exceptions can include signed URLs.
                print(kind, version, 'unavailable', type(exc).__name__, flush=True)
                failed += 1
    return failed


if __name__ == '__main__':
    os.umask(0o077)
    try:
        failures = mirror(Path(os.environ['SENECA_LAB_INBOX']).resolve(), os.environ['SENECA_LAB_DATASET'])
    except Exception as exc:
        print('Mirror unavailable', type(exc).__name__, flush=True)
        failures = 1
    raise SystemExit(int(bool(failures)))
