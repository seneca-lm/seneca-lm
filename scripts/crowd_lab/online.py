"""Only the launcher sees the study ticket. The GPU process sees bounded numeric files."""
import json
import math
import time
import urllib.error
import urllib.request

from profiles import CONTROL_COUNT, LAB, ROUNDS
from transfer import SITE, NoRedirect, Nope

SIZE=CONTROL_COUNT*4


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True),encoding='ascii')
    tmp.replace(path)


def send(ticket,op,turn,body=b'',*,replay=False):
    path=f'{SITE}/b4/{op}/{turn}'
    headers={'Authorization':'Bearer '+ticket,'Content-Type':'application/octet-stream',
             'Cache-Control':'no-store','User-Agent':'SENECA-Lab/1.0-beta.4'}
    size={'base':SIZE,'delta':2*SIZE,'metrics':0,'trials':0}[op]
    if replay and op=='delta':
        headers['X-Seneca-Replay']='controls-v1'
    for attempt in range(3):
        try:
            req=urllib.request.Request(path,data=body,headers=headers,method='POST')
            with urllib.request.build_opener(NoRedirect()).open(req, timeout=40) as response:
                raw=response.read(size+1)
                if len(raw)!=size:
                    raise Nope('Wrong experiment state size.')
                return raw,response.headers
        except urllib.error.HTTPError as error:
            if error.code<500:
                raise Nope('Beta 4 exchange unavailable. Check your enrollment.') from None
        except (OSError,TimeoutError,urllib.error.URLError):
            pass
        time.sleep(2**attempt)
    raise Nope('SENECA transfer interrupted. Reopen START to resume.')


class Relay:
    def __init__(self,ticket,folder,turn):
        self.ticket=ticket
        self.turn=turn
        self.folder=folder
        self.sent=False
        self.done=False
        self.request_replay=False

    def request(self,op,body=b''):
        return send(self.ticket,op,self.turn,body,replay=self.request_replay)

    def prepare(self,wd):
        raw,headers=self.request('base')
        self.base=int(headers['X-Base'])
        (wd/'base.bin').write_bytes(raw)
        block=int(headers['X-Block'])
        if not 0<=block<LAB['blocks']:
            raise Nope('Invalid block assignment.')
        (wd/'block').write_text(str(block),'ascii')
        print(f'Shared controls {self.turn+1}/{ROUNDS}  |  Starting version {self.base}',flush=True)

    def pump(self,wd):
        if not self.sent and (wd/'delta.bin').is_file():
            pending=self.folder/'pending.bin'
            data=(wd/'delta.bin').read_bytes()
            if len(data)!=SIZE or (pending.exists() and pending.read_bytes()!=data):
                raise Nope('Interrupted update changed. No second update was applied.')
            if not pending.exists():
                pending.write_bytes(data)
            states,h=self.request('delta',data)
            applied=int(h['X-Applied'])
            lag=applied-1-self.base
            if int(h['X-Base'])!=self.base or lag<0:
                raise Nope('Wrong base version.')
            self.item=dict(base=self.base,applied=applied,lag=lag,weight=1/(1+lag/LAB['half_steps']))
            (wd/'prior.bin').write_bytes(states[:SIZE])
            (wd/'applied.bin').write_bytes(states[SIZE:])
            save(wd/'accepted.json',self.item)
            self.sent=True
        if self.sent and not self.done and (wd/'scores.json').is_file():
            obj=json.loads((wd/'scores.json').read_text('ascii'))
            if set(obj)!={'base','immediate','before','after','undamped'} or not all(
                    math.isfinite(x) and 0<=x<=100 for x in obj.values()):
                raise Nope('Invalid validation result.')
            self.request('metrics',json.dumps(obj,sort_keys=True).encode('ascii'))
            self.item['ce']=obj
            save(self.folder/'exchange.json',self.item)
            (self.folder/'pending.bin').unlink(missing_ok=True)
            self.done=True
            print(f"Version {self.item['applied']}  |  Lag {self.item['lag']}  |  "
                  f"Weight {self.item['weight']:.3f}  |  CE {obj['before']:.5f} -> {obj['after']:.5f}",flush=True)
