"""Launcher and training signal tests. No GPU or network is required."""
import contextlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]/'scripts/crowd_lab'


@pytest.fixture
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'kit'))
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delenv('CROWDGPT_ATTN',raising=False)
    monkeypatch.delenv('SENECA_LAB_ATTN',raising=False)
    return importlib.import_module('lab_attention')


@pytest.mark.parametrize('name', ['cudnn','flash','efficient'])
def test_dispatcher_and_inductor_are_recognized(kit,name):
    op = 'aten::_scaled_dot_product_'+name+'_attention'
    direct = 'aten::_'+name+'_attention'
    assert kit.observed([op, op+'_backward']) == name
    assert kit.observed([direct+'_forward.default', direct+'_backward']) == name
    assert kit.observed([op]) is None
    assert kit.observed(['unrelated cuDNN annotation']) is None
    assert kit.observed([op,op+'_backward','aten::_scaled_dot_product_attention_math'])=='mixed'


def device(kit,monkeypatch,*,fail=False,hip=None):
    state = []
    @contextlib.contextmanager
    def scope():
        state.append('on')
        try:
            yield
        finally:
            state.pop()
    monkeypatch.setattr(kit,'only_cudnn',scope)
    def preflight(*args):
        assert state
        if fail:
            raise RuntimeError('no viable backend')
    monkeypatch.setattr(kit,'preflight',preflight)
    def original(q,k,v):
        assert bool(state) == q.is_cuda
    table = {'sdpa':original}
    def choose(*args):
        if table['sdpa'] is not original:
            table['sdpa'](NS(is_cuda=False),None,None)
            table['sdpa'](NS(is_cuda=True),None,None)
        return 'sdpa'
    selector = NS(_select_attention=choose,_attention_kernel=lambda dev:'sdpa',
                  _attn_key=lambda d:0,_ATTN_REPORT={0:{'tried':{'sdpa':'ok'}}},
                  _reset_attention_choice=lambda:None)
    client = NS(kernel_select=selector,crowd_v17=NS(kernels=NS(_ATTN_KERNELS=table)))
    torch = NS(version=NS(hip=hip),backends=NS(cudnn=NS(is_available=lambda:True)),
               cuda=NS(empty_cache=lambda:None))
    return torch,client,state,table,original


@pytest.mark.parametrize('mode,bf,hip,failed,forced',[
    ('auto',True,None,False,False), ('cudnn',False,None,False,False),
    ('cudnn',True,'rocm',False,False), ('cudnn',True,None,True,False),
    ('cudnn',True,None,False,True)])
def test_scope_and_safe_fallback(kit,monkeypatch,mode,bf,hip,failed,forced):
    monkeypatch.setenv('SENECA_LAB_ATTN',mode)
    t,c,state,table,original=device(kit,monkeypatch,fail=failed,hip=hip)
    attn=kit.Attention()
    with attn.stack:
        assert attn.select(t,c,NS(type='cuda'),bf,None,None)=='sdpa'
        assert table['sdpa'] is original and bool(state)==forced
        assert attn.forced == forced
        assert attn.fallback == (mode=='cudnn' and not forced)
        assert attn.current() == ('checking' if forced else 'sdpa')
    assert not state


@pytest.mark.parametrize('kind',['cudnn','efficient','missing'])
def test_only_confirmed_warmup_reports_cudnn(kit,monkeypatch,kind):
    monkeypatch.setenv('CROWDGPT_ATTN','cuDNN')
    t,c,state,_,_=device(kit,monkeypatch)
    names = ['aten::_'+kind+'_attention_'+d for d in ('forward','backward')]
    trace = NS(start=lambda:None,stop=lambda:None,key_averages=lambda:[NS(key=k) for k in names])
    t.profiler=NS(profile=lambda **kw:trace,ProfilerActivity=NS(CPU=1))
    attn=kit.Attention()
    with attn.stack:
        attn.select(t,c,NS(type='cuda'),True,None,None)
        with (contextlib.nullcontext() if kind=='cudnn' else pytest.raises(RuntimeError,match='Unconfirmed')):
            with attn.warmup(t):
                assert state and attn.current()=='checking'
        assert (attn.current()=='cudnn') == (kind=='cudnn')
    assert not state


def test_demotion_after_setup_requests_fresh_worker(kit,monkeypatch):
    monkeypatch.setenv('SENECA_LAB_ATTN','cudnn')
    t,c,state,_,_=device(kit,monkeypatch)
    attn=kit.Attention()
    with attn.stack:
        attn.select(t,c,NS(type='cuda'),True,None,None)
        attn.check_policy()
        c.kernel_select._attention_kernel=lambda dev:'sdpa_expanded'
        with pytest.raises(RuntimeError,match='cuDNN attention was demoted'):
            with attn.warmup(t):
                pytest.fail('must retry before tracing a demoted backend')
    assert not state


def test_retry_once_and_legacy_exclusion(kit,monkeypatch,tmp_path):
    import session
    monkeypatch.setenv('SENECA_LAB_ATTN','cudnn')
    attempts=[]
    def attempt(*args):
        attempts.append(args[-1])
        return session._RETRY if args[-1]=='cudnn' else True
    monkeypatch.setattr(session,'_attempt',attempt)
    for n in (16,24,32,40,600):
        attempts.clear()
        assert session.invoke(None,None,None,tmp_path,n)
        assert attempts==['cudnn','fallback']
    attempts.clear()
    session.invoke(None,None,None,tmp_path,8)
    session.invoke(None,None,None,tmp_path,32,tuning={'mode':'legacy'})
    assert attempts==['auto','auto']


def test_windows_worker_launch_and_local_result(kit,monkeypatch,tmp_path):
    import session
    import setup_env
    monkeypatch.setitem(sys.modules,'full_wire',NS(LONG={'steps':40}))
    root=tmp_path/'kit'
    root.mkdir()
    (root/'src').mkdir()
    for path in (ROOT/'kit').glob('*.py'):
        (root/path.name).touch()
    (root/'full_wire.py').touch()
    (tmp_path/'windows.bin').touch()
    monkeypatch.setattr(session,'ROOT',root)
    monkeypatch.setenv('SENECA_LAB_ATTN','cudnn')
    monkeypatch.setenv('CROWDGPT_TOKEN','private')
    monkeypatch.setattr(subprocess,'CREATE_NO_WINDOW',0x08000000,raising=False)
    def spawn(cmd,**kwargs):
        assert kwargs['creationflags']==0x08000000
        assert kwargs['env']['SENECA_LAB_ATTN']=='cudnn'
        assert 'CROWDGPT_TOKEN' not in kwargs['env']
        wd=Path(cmd[-2])
        (wd/'result.json').write_text('{"status":"ok"}')
        kwargs['stdout'].write(b'SENECA_LIVE {"phase":"training","steps":16,"attention":"cudnn"}\n')
        kwargs['stdout'].flush()
        return NS(poll=lambda:0,returncode=0)
    monkeypatch.setattr(subprocess,'Popen',spawn)
    assert session.invoke('python',tmp_path,tmp_path/'results',tmp_path/'scratch',16)=={'status':'ok'}
    assert json.loads((tmp_path/'results/attention.json').read_text())==dict(attention='cudnn',fallback=False)
    assert setup_env.NO_WINDOW == (0x08000000 if os.name=='nt' else 0)


def test_separate_profiles_and_no_stale_auto_choice(kit,monkeypatch,tmp_path):
    import async_profile
    monkeypatch.setattr(async_profile,'selected_device',lambda exe:('abc',16000,True))
    old=async_profile.ProfileCache(tmp_path,'exe')
    old.remember('fla-tuned')
    monkeypatch.setenv('SENECA_LAB_ATTN','cudnn')
    new=async_profile.ProfileCache(tmp_path,'exe')
    assert old.read()=='fla-tuned' and new.read() is None
    assert new.key!=old.key
