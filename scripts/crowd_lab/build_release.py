"""Bundle the readable test harness plus the exact upstream Python sources."""
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'kit'))
from protocol import RELEASE, LEGACY_RELEASE

CMD=r'''@echo off
setlocal
cd /d "%~dp0"
set "PY=%LOCALAPPDATA%\SenecaF17\env\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\CrowdGPT\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\.venvs\crowdgpt\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "MODE="
if /I "%~1"=="--async" set "MODE=--async"
if /I "%~1"=="--async-peer" set "MODE=--async-peer"
if /I "%~1"=="--async-peer-fp32" set "MODE=--async-peer-fp32"
if /I "%~1"=="--async-peer-cpu" set "MODE=--async-peer-cpu"
if /I "%~1"=="--async-fp32" set "MODE=--async-fp32"
if /I "%~1"=="--async-cpu" set "MODE=--async-cpu"
if /I "%~1"=="--async-results" set "MODE=--async-results"
if /I "%~1"=="--setup" set "MODE=--setup"
if /I "%~1"=="--compare" set "MODE=--compare"
if /I "%~1"=="--tune" set "MODE=--tune"
if /I "%~1"=="--live-compare" set "MODE=--live-compare"
if /I "%~1"=="--spk3-check" set "MODE=--spk3-check"
if /I "%~1"=="--repeat" set "MODE=--repeat"
if /I "%~1"=="--send-comparison" set "MODE=--send-comparison"
if /I "%~1"=="--check" set "MODE=--check"
if /I "%~1"=="--results" set "MODE=--results"
if not "%~1"=="" if not defined MODE exit /b 2
if not "%~2"=="" exit /b 2
"%PY%" -I -B -X utf8 start.py %MODE%
set "RC=%ERRORLEVEL%"
if not defined MODE pause
exit /b %RC%
'''
SH='''#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
exec python3 -I -B -X utf8 start.py "$@"
'''


def client_files(repo, revision, folder):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    names=git('ls-tree','-r','--name-only',revision,'--','client.py','LICENSE','crowdgpt','scripts/bench_cohort_vram.py').decode().splitlines()
    if 'client.py' not in names or 'LICENSE' not in names:
        raise ValueError('Missing client')
    p=subprocess.Popen(['git','-C',str(repo),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    content,_=p.communicate(''.join(f'{revision}:{n}\n' for n in names).encode())
    if p.returncode:
        raise RuntimeError('Client source could not be read')
    files={}
    for name in names:
        header,content=content.split(b'\n',1)
        _,kind,size=header.split()
        if kind!=b'blob' or '..' in name or name.startswith('/') or not name.endswith(('.py','.LICENSE','.txt','LICENSE')):
            raise ValueError('Unexpected client asset')
        end=int(size)
        files['kit/'+folder+'/'+name]=content[:end]
        content=content[end+1:]
    return files


def build(repo,output):
    files=client_files(repo, RELEASE, 'src')
    files.update(client_files(repo, LEGACY_RELEASE, 'reference449'))
    for name in ('kit/placement_test.py','kit/telemetry.py','kit/lab_attention.py','tune.py','async_profile.py','async_run.py'):
        files[name]=(BASE/name).read_bytes().replace(b'\r\n',b'\n')
    files['kit/full_wire.py']=(BASE.parents[1]/'seneca/full_wire.py').read_bytes().replace(b'\r\n',b'\n')
    for name in ('async_download.py','full_client.py','kit/full_gpu.py','desktop.py','kit/gpu_check.py','kit/setup_env.py','kit/wheels.json','kit/session.py','kit/worker.py','kit/sketch.py','kit/protocol.py','kit/study.py','kit/live_view.py','kit/profiles.py','kit/exchange_gpu.py','start.py','benchmark.py','online.py','transfer.py','README.md','build_release.py'):
        files[name]=(BASE/name).read_bytes().replace(b'\r\n',b'\n')
    files['LICENSE']=files['kit/src/LICENSE']
    files['START.cmd']=CMD.replace('\n','\r\n').encode('ascii')
    files['COMPARE.cmd']=(b'@echo off\r\ncall "%~dp0START.cmd" --compare\r\n'
                          b'set "RC=%ERRORLEVEL%"\r\npause\r\nexit /b %RC%\r\n')
    for action in ('async','async-peer','async-peer-cpu','async-peer-fp32','async-results','tune','live-compare','spk3-check'):
        files[action.upper()+'.cmd']=files['COMPARE.cmd'].replace(b'--compare',b'--'+action.encode('ascii'))
    files['kit/compare.py']=(BASE/'kit/compare.py').read_bytes().replace(b'\r\n',b'\n')
    files['start.sh']=SH.encode('ascii')
    for action, target in (('CUDNN.cmd','START.cmd'), ('ASYNC-CUDNN.cmd','ASYNC.cmd')):
        files[action]=('@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\n'
                       'set "SENECA_LAB_ATTN=cudnn"\r\ncall "'+target+'"\r\nexit /b %ERRORLEVEL%\r\n').encode('ascii')
    files['kit/SHA256SUMS']=''.join(f'{hashlib.sha256(data).hexdigest()}  {name[4:]}\n'
        for name,data in sorted(files.items()) if name.startswith('kit/')).encode()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo('SENECA-Lab/'+name)
            info.create_system=3
            info.external_attr=(0o100755 if name=='start.sh' else 0o100644)<<16
            z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    print(hashlib.sha256(Path(output).read_bytes()).hexdigest(),output)


if __name__=='__main__':
    build(*sys.argv[1:])
