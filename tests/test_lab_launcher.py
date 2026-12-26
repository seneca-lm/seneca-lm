"""Launcher regressions with no network, user credentials or real GPU work."""
import hashlib
import io
import importlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

KIT = Path(__file__).resolve().parents[1] / 'scripts' / 'crowd_lab'


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.syspath_prepend(str(KIT / 'kit'))
    monkeypatch.syspath_prepend(str(KIT))
    modules = ('transfer', 'session', 'protocol', 'study', 'live_view')
    saved = {k: sys.modules.pop(k) for k in modules if k in sys.modules}
    try:
        yield importlib.import_module('transfer')
    finally:
        for k in modules:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


@pytest.mark.parametrize('delay,expected',[('342',342),('0',None),('nan',None),('-1',None),('999999999',None)])
def test_limited_join_only_passes_bounded_wait_and_reason(tmp_path,transport,monkeypatch,delay,expected):
    from types import SimpleNamespace
    def deny(req,timeout):
        assert req.headers['X-seneca-mode']=='async'
        headers={'Retry-After':delay,'X-Seneca-Limit':'async','X-Other':'private'}
        raise transport.urllib.error.HTTPError(req.full_url,429,'private',headers,None)
    monkeypatch.setattr(transport.urllib.request,'build_opener',lambda *a:SimpleNamespace(open=deny))
    with pytest.raises(transport.EnrollmentFull) as info:
        transport.reserve(tmp_path,mode='async')
    assert info.value.details==({'phase':'async','eta':expected} if expected else {'phase':'async'})
    assert not (tmp_path/'session.token').exists()


def cached(folder, t):
    for n in t.STEPS:
        dest=folder / str(n)
        dest.mkdir()
        (dest / 'run.log').write_text('private log')
        packet=b'packet' + bytes(str(n),'ascii')
        (dest / 'packet.gz').write_bytes(packet)
        obj = dict.fromkeys(t.MEASUREMENTS, 0)
        del obj['platform']  # legacy exact kit
        obj.update(status='ok', n=n, run=t.RUN, client=t.RELEASE, gpu='RTX5080', backend='CUDA',
                   packet_bytes=len(packet), gzip_sha256=hashlib.sha256(packet).hexdigest())
        (dest / 'result.json').write_text(json.dumps(obj))


@pytest.mark.parametrize('revision',[None,'9cea61090176e93e5b2a607641066f00fa8f1bdc','unknown'])
def test_cached_reference_cannot_mix_trainers(tmp_path,transport,revision):
    cached(tmp_path,transport)
    dest=tmp_path/'24'
    assert transport.complete(dest,24)
    info=dest/'result.json'
    data=json.loads(info.read_text())
    if revision is None:
        del data['client']
    else:
        data['client']=revision
    info.write_text(json.dumps(data))
    assert not transport.complete(dest,24)
    with pytest.raises(transport.Nope):
        transport.package(tmp_path)


def test_deterministic_private_package(tmp_path, transport):
    t = transport
    cached(tmp_path,t)
    (tmp_path / 'session.token').write_text('private token')
    first = t.package(tmp_path).read_bytes()
    second = t.package(tmp_path)
    assert first == second.read_bytes()
    assert b'private' not in first
    with zipfile.ZipFile(second) as z:
        assert set(z.namelist()) == {'24.json','24.gz','600.json','600.gz'}
        assert json.loads(z.read('24.json'))['platform'] in ('Linux','Windows')
    path=tmp_path / '24' / 'result.json'
    obj = json.loads(path.read_text())
    path.write_text(json.dumps(dict(obj, notes='private')))
    with pytest.raises(t.Nope,match="Unexpected measurement fields"):
        t.package(tmp_path)
    assert second.read_bytes() == first


def test_reject_damaged_packet(tmp_path,transport):
    cached(tmp_path,transport)
    (tmp_path / '600' / 'packet.gz').write_bytes(b'damaged')
    with pytest.raises(transport.Nope, match='failed verification'):
        transport.package(tmp_path)


@pytest.mark.parametrize('publish',[True,False])
def test_lost_ack_and_repeat_launch(tmp_path,transport,monkeypatch,publish):
    t = transport
    archive = tmp_path / 'archive.zip'
    archive.write_bytes(b'0123456789')
    monkeypatch.setattr(t,'PART',4)
    monkeypatch.setattr(t.time, 'sleep', lambda delay: None)
    sent = bytearray()
    sent_offsets = []
    def call(action,ticket,data=None,extra=None):
        if action=='part':
            assert extra.get('X-Seneca-Publication')==('summary-v1' if publish and len(sent)==8 else None)
            assert int(extra['X-Part-Offset']) == len(sent)
            sent_offsets.append(len(sent))
            sent.extend(data)
            if len(sent) == 4:
                raise TimeoutError('Lost first acknowledgement')
        else:
            assert action == 'receipt'
        return dict(offset=len(sent), size=10 if sent else 0, sha256=t.sha(archive),chunk=4,
                    state='queued' if len(sent)==10 else 'uploading')
    monkeypatch.setattr(t,'call',call)
    assert t.upload('dummy',archive,publish=publish)['state'] == 'queued'
    assert t.upload('dummy',archive)['state'] == 'queued'
    assert sent_offsets == [0,4,8] and sent == archive.read_bytes()


def test_expired_ticket_renews_only_unfinished_uploads(tmp_path,transport,monkeypatch):
    t = transport
    (tmp_path/'session.token').write_text('x'*43)
    (tmp_path/'received.txt').write_text('done')
    def expired(action,ticket=None,data=None,extra=None):
        if action=='join':
            assert extra=={'X-Seneca-Mode':'benchmark'}
            return dict(ticket='y'*43)
        if ticket=='x'*43:
            raise t.Nope('Access declined or expired.')
        return dict(state='waiting')
    monkeypatch.setattr(t,'call',expired)
    with pytest.raises(t.Nope,match='already submitted'):
        t.reserve(tmp_path)
    (tmp_path/'received.txt').unlink()
    assert t.reserve(tmp_path) == ('y'*43,dict(state='waiting'))


def test_same_task_on_every_device(transport):
    from study import PLAN,hardware
    from profiles import settings
    from seneca.coordinator.lab_intake import ASSIGNMENT_455,STUDY
    assert transport.RUN==STUDY and PLAN==ASSIGNMENT_455
    assert PLAN['steps']==[24,600] and PLAN['context']==4096 and PLAN['batch']==2
    assert PLAN['accumulation']==8 and PLAN['seed']==30
    for gib in (4,6,8,10,12):
        memory=settings('torch-lean',gib-2.5,gib,'RTX3060','CUDA')
        assert memory['serial'] and memory['ckpt']==28 and memory['chunk']<=128
    assert not settings('fla-tuned',13.13,15.9,'RTX5080','CUDA')['serial']
    assert settings('fla-matched',12,16,'RTX5080','CUDA')['serial']
    assert hardware('AMD Radeon AI PRO R9700','ROCM')=='R9700'
    assert settings('fla-tuned',29.3,31.8,'R9700','ROCM',legacy=True)['ckpt']==8
    for kernel in ('fla','torch'):
        assert settings(kernel+'-tuned',29.3,31.8,'R9700','ROCM')['ckpt'] is None


def diagnostic(t,n):
    return dict(run=t.RUN,status='oom',n=n,phase='forward_backward',steps=2,capacity_mib=6000,
        budget_mib=3600,peak_mib=4300,gpu='RTX3060',backend='CUDA',platform='Windows',
        kernel='fla',elapsed_s=12,serial=True,resident=4,ckpt=28,chunk=32)


@pytest.mark.parametrize("stage,files",[(24,{'failure.json'}),(600,{'24.json','24.gz','failure.json'})])
def test_only_completed_updates_and_diagnostic(tmp_path,transport,stage,files):
    cached(tmp_path,transport)
    err=diagnostic(transport,stage)
    (tmp_path/'failure.json').write_text(json.dumps(err))
    with zipfile.ZipFile(transport.package(tmp_path)) as z:
        assert set(z.namelist())==files and json.loads(z.read('failure.json'))==err
    err['traceback']='private path'
    (tmp_path/'failure.json').write_text(json.dumps(err))
    with pytest.raises(ValueError):
        transport.package(tmp_path)


@pytest.mark.parametrize("current,expected",[(1800,4300),(4600,4600)])
def test_oom_preserves_peak_across_windows(tmp_path,transport,monkeypatch,current,expected):
    from session import stopped
    import runpy
    from types import SimpleNamespace
    cuda=SimpleNamespace(is_initialized=lambda:True, max_memory_reserved=lambda:current*2**20)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(sys,'path',sys.path.copy())
    monkeypatch.delitem(sys.modules,'sketch',raising=False)
    worker=runpy.run_path(str(KIT/'kit'/'worker.py'))
    err=diagnostic(transport,24)
    worker['plan'].update({k:v for k,v in err.items() if k not in ('status','phase','steps','elapsed_s')})
    worker['progress'].update(phase=err['phase'],steps=err['steps'])
    event=worker['failure']('oom')
    (tmp_path/'result.json').write_text(json.dumps(event))
    assert stopped(tmp_path/'24',tmp_path,'oom',12) is False
    assert json.loads((tmp_path/'failure.json').read_text())==dict(err,peak_mib=expected)


def test_timeout_report_does_not_read_log(tmp_path,transport):
    from session import stopped
    d=tmp_path/'24'
    d.mkdir()
    obj=diagnostic(transport,24)
    del obj['status'],obj['elapsed_s']
    (tmp_path/'progress.json').write_text(json.dumps(obj))
    (d/'run.log').write_text('private log data')
    assert stopped(d,tmp_path,'time_limit',1801) is False
    with zipfile.ZipFile(transport.package(tmp_path)) as z:
        assert json.loads(z.read('failure.json'))==dict(obj,status='time_limit',elapsed_s=1801)


def test_rolling_throughput_skips_warmup_and_includes_optimizer(transport):
    from live_view import rate
    assert rate(0, []) is None
    assert rate(2, [], 4) == 4096
    assert rate(8, [16]) == 4096
    assert rate(9, [900], 2) == 4096
    assert rate(24, [900, 16, 48]) == 2048
    assert rate(49, [900, 150, 16, 16, 16, 16], 2) == 4096


def test_live_console_handles_partial_records_and_narrow_terminals(tmp_path,transport,monkeypatch):
    from live_view import LiveView, PREFIX
    from types import SimpleNamespace
    stream=io.StringIO()
    stream.isatty=lambda:True
    monkeypatch.setattr('shutil.get_terminal_size', lambda:SimpleNamespace(columns=68))
    view=LiveView(24,stream)
    log=tmp_path/'run.log'
    frame=dict(phase='training',steps=16,reserved=9.125,speed=4096,loss=4.125)
    log.write_bytes(b'private log\n'+PREFIX.encode()+json.dumps(frame).encode())
    view.refresh(log,12)
    assert '4096' not in stream.getvalue()
    with log.open('ab') as f:
        f.write(b'\r\n')
    view.refresh(log,13)
    line=stream.getvalue().split('\r')[-1].strip()
    assert '16/24' in line and '4,096' in line and '9.12' in line and '4.1250' in line
    assert '~20:16' in line  # 8 steps left here, then 600, at 2 s each
    assert 'private' not in stream.getvalue()
    assert view.offset==log.stat().st_size
    assert len(line)<68


def test_eta_training_only_and_zero_loss(transport):
    from live_view import LiveView
    view=LiveView(600)
    view.phase='training'
    view.frame=dict(steps=1,reserved=10,speed=4096,loss=0.)
    assert 'warm-up' in view.line(5,80)
    view.frame['steps']=585
    line=view.line(20,80)
    assert 'ETA ~00:30' in line and 'Loss 0.0000' in line
    view.phase='encode'
    assert 'Encoding' in view.line(21,80) and 'ETA' not in view.line(21,80)


def test_summary_local_only_reuses_results_and_handles_stopped_stage(tmp_path,transport):
    from live_view import summary
    assert not summary(tmp_path)
    cached(tmp_path,transport)
    for n in transport.STEPS:
        path=tmp_path/str(n)/'result.json'
        obj=json.loads(path.read_text())
        obj.update(seconds=[64]+[16]*(n//8-1),reserved=[15360]+[10240]*(n//8-1),
                   ce=[6]*8+[4.125]*(n-8))
        path.write_text(json.dumps(obj))
    original=transport.package(tmp_path).read_bytes()
    text=summary(tmp_path)
    assert text.count('4,096 tok/s')==2 and text.count('15.00 GiB')==2
    assert '4.1250' in text and '01:36' in text and '20:48' in text
    assert transport.package(tmp_path).read_bytes()==original
    (tmp_path/'600'/'result.json').unlink()
    (tmp_path/'failure.json').write_text(json.dumps(diagnostic(transport,600)))
    output=summary(tmp_path)
    assert output.count('tok/s')==1 and '2/600' in output and 'oom' in output
