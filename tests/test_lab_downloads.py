"""Synthetic history, transport faults and read-only mirror boundaries."""
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from seneca.coordinator import lab_full, lab_mirror
from seneca.coordinator.lab_intake import Inbox, digest

URL = 'https://cdn-lfs-us-1.hf.co/objects/test?Expires=4102444800'
DATA = bytes(range(37))
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def dl(monkeypatch):
    folder = Path(__file__).parents[1]/'scripts/crowd_lab'
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.syspath_prepend(str(folder/'kit'))
    monkeypatch.delitem(sys.modules, 'async_download', raising=False)
    return importlib.import_module('async_download')


def download(dl, dest, source, check=lambda:None, link=lambda:None, cache=None, data=DATA):
    item = dict(size=len(data), sha=hashlib.sha256(data).hexdigest())
    events = []
    meter = dl.Progress([item], lambda name, **event: events.append(event))
    dl.fetch(dest, item, 4, check, source, link, cache, meter)
    assert dest.read_bytes() == data
    assert events[-1]['received'] == events[-1]['size'] == len(data)
    return events


def direct(pos, length):
    return DATA[pos:pos+length]


def test_bounded_parallel_out_of_order(dl, tmp_path):
    started = threading.Barrier(4, timeout=5)
    completed = []
    def source(pos, length):
        if pos < 16:
            started.wait()
        if pos == 0:
            time.sleep(.04)
        completed.append(pos)
        return direct(pos, length)
    events = download(dl, tmp_path/'x.bin', source)
    assert completed[0] != 0 and sorted(completed) == list(range(0, len(DATA), 4))
    assert dl.WORKERS == 4
    assert [e['received'] for e in events] == sorted(e['received'] for e in events)


def test_resume_at_ordered_boundary_and_stop(dl, tmp_path):
    dest = tmp_path/'x.bin'
    part = dest.with_suffix('.partial')
    stop = threading.Event()
    def interrupt(pos, length):
        if pos >= 4:
            stop.set()
        return direct(pos, length)
    def cancel():
        if stop.is_set():
            raise InterruptedError
    with pytest.raises(InterruptedError):
        download(dl, dest, interrupt, check=cancel)
    assert not dest.exists()
    part.write_bytes(DATA[:11])
    calls = []
    download(dl, dest, lambda pos, n: calls.append(pos) or direct(pos,n))
    assert min(calls) == 8 and not part.exists()


def test_cache_across_sessions_rechecks_hash_and_evicts(dl, tmp_path, monkeypatch):
    cache = tmp_path/'cache'
    download(dl, tmp_path/'a', direct, cache=cache)
    (tmp_path/'a').unlink()
    never = lambda *a: pytest.fail('unexpected request')
    download(dl, tmp_path/'b', never, link=never, cache=cache)
    (tmp_path/'b').unlink()
    (cache/SHA).write_bytes(b'!'*len(DATA))
    download(dl, tmp_path/'c', direct, cache=cache)
    assert (cache/SHA).read_bytes() == DATA
    monkeypatch.setattr(dl, 'CACHE_BYTES', len(DATA))
    download(dl, tmp_path/'d', lambda pos, n: b'z'*n, data=b'z'*len(DATA), cache=cache)
    assert not (cache/SHA).exists()
    assert (tmp_path/'c').read_bytes() == DATA


@pytest.mark.parametrize('bad', ['error','digest','range'])
def test_fallback_and_no_corrupt_promotion(dl, tmp_path, monkeypatch, bad):
    def mirror(url, pos, n, size):
        if bad=='error':
            raise TimeoutError
        if bad=='range':
            raise dl.Nope('bad range')
        return b'x'*n
    monkeypatch.setattr(dl, 'mirror_part', mirror)
    download(dl, tmp_path/'correct.bin', direct, link=lambda:URL)
    with pytest.raises(dl.Nope):
        download(dl, tmp_path/'wrong.bin', lambda pos,n: b'x'*n, link=lambda:URL,
                 cache=tmp_path/'cache')
    assert not (tmp_path/'wrong.bin').exists() and not (tmp_path/'cache'/SHA).exists()


def test_mirror_request_has_no_participation_token(dl, monkeypatch):
    class Response(io.BytesIO):
        status = 206
        headers = {'Content-Range':'bytes 4-7/37'}
    class Opener:
        def open(self, request, timeout):
            assert not request.has_header('Authorization')
            assert request.get_header('Range') == 'bytes=4-7'
            return Response(DATA[4:8])
    monkeypatch.setattr(dl.urllib.request, 'build_opener', lambda *args:Opener())
    for host in ('cdn-lfs-us-1.hf.co', 'us.aws.cdn.hf.co', 'cas-bridge.xethub.hf.co'):
        url = URL.replace('cdn-lfs-us-1.hf.co',host)
        assert lab_mirror.valid_url(url) and dl.mirror_part(url,4,4,len(DATA)) == DATA[4:8]
    for url in ('http://cdn-lfs.hf.co/x','https://cdn-lfs.hf.co@other.invalid/x',
                'https://cdn-lfs.hf.co.other.invalid/x','https://127.0.0.1/'):
        with pytest.raises(dl.Nope):
            dl.mirror_part(url,4,4,len(DATA))
    Response.headers = {'Content-Range':'bytes 0-3/37'}
    with pytest.raises(dl.Nope):
        dl.mirror_part(URL,4,4,len(DATA))


def test_scoped_mirror_and_snapshot(tmp_path, monkeypatch):
    inbox = Inbox(tmp_path)
    j = lab_full.Journal(inbox, long=True)
    key = digest(inbox.issue())
    other = digest(inbox.issue())
    monkeypatch.setattr(lab_full, 'SNAP_BYTES', len(DATA))
    monkeypatch.setattr(lab_mirror, 'SNAP_BYTES', len(DATA))
    monkeypatch.setattr(lab_mirror, 'BASE', 1)
    with j.write() as db:
        db.execute("INSERT INTO turns(client,turn,base,version,state,sha,size) VALUES('a',0,0,1,'accepted',?,?)",
                   (SHA,len(DATA)))
        db.execute("INSERT INTO turns(client,turn,base,version,state,sha,size) VALUES('b',0,0,2,'queued',?,?)",
                   (SHA,len(DATA)))
        db.execute('INSERT INTO turns(client,turn,base) VALUES(?,0,2)', (key,))
        db.execute('INSERT INTO turns(client,turn,base) VALUES(?,0,16)', (other,))
        db.execute('INSERT INTO snapshots(version,sha) VALUES(16,?)', (SHA,))
        objects = list(lab_mirror.verified_objects(db))
        assert [x[:2] for x in objects] == [('snapshot',16),('packet',1)]
        snap = j.snap_path(16)
        snap.write_bytes(DATA)
        assert lab_mirror.materialize(db, tmp_path, objects[0], tmp_path) == snap
        snap.write_bytes(DATA[::-1])
        with pytest.raises(ValueError):
            lab_mirror.materialize(db, tmp_path, objects[0], tmp_path)
    assert j.mirror(key,'packet',1) is None
    home = tmp_path/'async-cdn'
    home.mkdir()
    record = home/(SHA+'.json')
    record.write_text(json.dumps(dict(size=len(DATA),url=URL)))
    assert j.mirror(key,'packet',1) == j.mirror(other,'snapshot',16) == URL
    assert j.mirror(key,'packet',2) is None
    for target,kind,version in [(other,'packet',1),(key,'snapshot',16),(key,'packet',3),(other,'packet',16)]:
        with pytest.raises(lab_full.HTTPException):
            j.mirror(target,kind,version)
    record.write_text(json.dumps(dict(size=len(DATA),url=URL.replace('4102444800','1'))))
    assert j.mirror(key,'packet',1) is None
