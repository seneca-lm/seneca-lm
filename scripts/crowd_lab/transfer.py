"""Fixed-host SENECA transport for study packets and opt-in comparisons."""
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import zipfile

from protocol import RUN, STEPS, RELEASE, sha
from session import complete
from study import check_event

SITE = 'https://seneca-lm.net/v1/lab'
PART = 4*1024**2
MEASUREMENTS = frozenset("""
    gpu backend platform attention compiled serial loss_ckpt head torch bits triton
    compile_s encode_s resident ckpt norm packet_bytes update_sha256 gzip_sha256
    seconds allocated reserved ce objective status run n model data client kernel
    precision input_sha256 fla
""".split())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError("Unexpected upload redirect. Stop and check the SENECA website.")


class Nope(RuntimeError):
    pass


class PeerUnavailable(Nope):
    """The coordinator currently offers regular Async only."""


class EnrollmentFull(Nope):
    """Public enrollment or the network's daily allowance has been reached."""

    def __init__(self, message='No new slots available.', *, phase='slots', eta=None):
        self.details = dict(phase=phase)
        if eta is not None:
            self.details['eta'] = eta
            message += f' Check again in {(eta+59)//60} min.'
        super().__init__(message)

    @classmethod
    def from_headers(cls, headers):
        reason = (headers or {}).get('X-Seneca-Limit')
        delay = (headers or {}).get('Retry-After','')
        seconds = int(delay) if re.fullmatch('[0-9]{1,6}', delay) else 0
        if reason not in ('async','benchmark','slots'):
            reason = 'slots'
        return cls(limit_label(reason), phase=reason, eta=seconds if 0 < seconds <= 604800 else None)


def limit_label(phase):
    return {'async':'Async limit reached for this network.',
            'benchmark':'Benchmark limit reached for this network.',
            'closed':'The Async study has ended.',
            'assignments':'All study blocks are assigned.'}.get(phase,'No new slots available.')


def call(action, ticket=None, data=None, extra=None):
    headers = {'User-Agent':'SENECA-Lab/1.0', 'X-Seneca-Study':RUN, 'Cache-Control':'no-store'}
    if action=='study':
        headers['X-Seneca-Trainer']=RELEASE
    if ticket:
        headers['Authorization']='Bearer '+ticket
    if extra:
        headers.update(extra)
    method={'join':'POST','receipt':'GET','part':'PUT','study':'GET','compare':'POST'}[action]
    req=urllib.request.Request(SITE+'/'+action, data=data, headers=headers, method=method)
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=100) as f:
            reply=json.loads(f.read(4096))
    except urllib.error.HTTPError as error:
        if error.code==429 and action=='join':
            raise EnrollmentFull.from_headers(error.headers) from None
        if error.code==429:
            raise Nope('Request limit reached. Please try again later.') from None
        if error.code in (401,403):
            raise Nope('Access declined or expired. Check the study page.') from None
        if error.code in (400,404,413,422):
            raise Nope('Study unavailable or package incompatible. Check for a newer release.') from None
        raise
    if reply.get('study')!=RUN:
        raise Nope('Unexpected study response.')
    return reply


def reserve(folder, *, mode='benchmark'):
    file=folder/'session.token'
    if file.exists():
        ticket=file.read_text('ascii').strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{43}',ticket):
            raise Nope('Damaged receipt in the local test folder.')
        try:
            return ticket,call('receipt',ticket)
        except Nope as exc:
            if 'expired' not in str(exc):
                raise
            if (folder/'received.txt').exists():
                raise Nope('This study was already submitted. No additional work is needed.') from None
            # Renew only an unfinished submission after explicit consent on this launch.
            file.unlink()
    ticket=call('join',data=b'',extra={'X-Seneca-Mode':mode})['ticket']
    if not re.fullmatch(r'[A-Za-z0-9_-]{43}',ticket):
        raise Nope('Unexpected registration reply.')
    with os.fdopen(os.open(file,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w',encoding='ascii') as f:
        f.write(ticket)
    return ticket,call('receipt',ticket)


def package(folder, *, local_check=False):
    archive=folder/('SENECA-455-SPK3.zip' if local_check else 'updates.zip')
    tmp=folder/'updates.tmp'
    stop=None
    diag=folder/'failure.json'
    if local_check and diag.exists():
        raise Nope('The local check did not finish.')
    if diag.exists():
        if diag.is_symlink() or diag.stat().st_size>4096:
            raise Nope('Invalid diagnostic.')
        stop=check_event(json.loads(diag.read_text('ascii')))
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        for n in ((24,) if local_check else STEPS):
            if stop and stop['n']==n:
                z.writestr(zipfile.ZipInfo('failure.json'),json.dumps(stop,sort_keys=True).encode('ascii'))
                break
            path=folder/str(n)
            if not complete(path,n):
                raise Nope('A saved update failed verification. Reopen START to try again.')
            for ext,name in [('json','result.json'),('gz','packet.gz')]:
                source=path/name
                if source.is_symlink() or source.stat().st_size>(100000 if ext=='json' else 120000000):
                    raise Nope('Unexpected result file.')
                # Fixed names and timestamps make retries identical.
                data=source.read_bytes()
                if ext=='json':
                    record=json.loads(data)
                    # The earlier Exact kit stored results in the same OS-specific folder.
                    if 'platform' not in record and (record.get('gpu'),record.get('backend')) in (
                            ('RTX5080','CUDA'),('R9700','ROCM')):
                        record['platform']='Windows' if os.name=='nt' else 'Linux'
                    if set(record) not in (MEASUREMENTS,MEASUREMENTS|{'execution'}):
                        raise Nope('Unexpected measurement fields. No results sent.')
                    data=json.dumps(record,sort_keys=True,allow_nan=False).encode('ascii')
                z.writestr(zipfile.ZipInfo(f'{n}.{ext}'),data)
    tmp.replace(archive)
    return archive


def upload(ticket,archive,*,publish=False):
    size=archive.stat().st_size
    hexdigest=sha(archive)
    failures=0
    reply=None
    with archive.open('rb') as f:
        while True:
            try:
                if reply is None:
                    reply=call('receipt',ticket)
                if reply['size'] and (reply['size']!=size or reply['sha256']!=hexdigest):
                    raise Nope('Saved transfer belongs to another file. No data overwritten.')
                pos=reply['offset']
                if not 0<=pos<=size or reply['chunk']!=PART:
                    raise Nope('Unexpected saved offset.')
                if pos==size:
                    return reply
                f.seek(pos)
                buf=f.read(PART)
                headers={'Content-Type':'application/octet-stream',
                    'X-Result-Size':str(size),'X-Part-Offset':str(pos),'X-Result-Sha256':hexdigest}
                if publish is True and pos+len(buf)==size:
                    headers['X-Seneca-Publication']='summary-v1'
                reply=call('part',ticket,buf,headers)
                if reply['offset']!=pos+len(buf):
                    raise Nope('Upload position changed.')
                failures=0
                print(f'\rSending to SENECA  {100*reply["offset"]/size:5.1f}%',end='',flush=True)
            except (OSError,TimeoutError,urllib.error.URLError):
                failures+=1
                if failures>5:
                    raise Nope('Network interrupted. Reopen START to resume the upload.') from None
                reply=None
                time.sleep(2**failures)
