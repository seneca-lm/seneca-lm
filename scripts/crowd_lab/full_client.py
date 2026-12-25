"""Fixed SENECA API. The offline GPU process receives only checked numeric packets."""
import json
import re
import shutil
import urllib.error
import urllib.request

from full_wire import SPEC, BASE, LIMIT, weight
from online import save
from protocol import RUN, sha
from profiles import PROBES
from transfer import SITE, NoRedirect, Nope


def request(path, ticket=None, *, body=None, headers=None, length=None):
    # Use the same application identity as the Beta 4 study transport.
    headers = {'User-Agent':'SENECA-Lab/1.0', 'X-Seneca-Study':RUN,
               'Cache-Control':'no-store', **(headers or {})}
    if ticket:
        headers['Authorization'] = 'Bearer '+ticket
    method = 'GET' if body is None else 'PUT' if body else 'POST'
    req = urllib.request.Request(SITE+'/full/'+path, data=body, headers=headers, method=method)
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=60) as reply:
            raw = reply.read((length or 8192)+1)
            if length is None:
                return json.loads(raw)
            if len(raw)==length:
                return raw
    except (OSError, ValueError):
        pass
    raise Nope('Pilot unavailable, closed or interrupted')


def available():
    info = request('study')
    if info.get('spec') != SPEC or info['version'] >= SPEC['versions']:
        raise Nope('Pilot closed')


def history(folder, ticket, assignment, check):
    packets = assignment['history']
    if (type(assignment['block']) is not int or not 0 <= assignment['block'] < 24
            or not len(packets) == assignment['base'] < SPEC['versions']):
        raise Nope('Wrong version')
    for index, item in enumerate(packets, 1):
        size = item['size']
        if (item['version'] != index or type(size) is not int or not BASE < size <= LIMIT
                or not re.fullmatch('[a-f0-9]{64}',item['sha']) or not 0 <= item['lag'] < index):
            raise Nope('Invalid update metadata')
        weight(item['lag'])
        dest = folder/f'{index}.bin'
        if dest.exists() and sha(dest) == item['sha']:
            continue
        tmp = dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            for offset in range(0,size,SPEC['part']):
                check()
                f.write(request(f'packet/{index}/{offset}',ticket,
                                length=min(SPEC['part'],size-offset)))
        if sha(tmp) != item['sha']:
            raise Nope('Wrong update digest')
        tmp.replace(dest)


class Pilot:
    def __init__(self, folder, assignment):
        self.folder = folder
        self.assignment = assignment

    def prepare(self, wd):
        for item in self.assignment['history']:
            name = str(item['version'])+'.bin'
            shutil.copyfile(self.folder/name, wd/name)
        save(wd/'pilot.json',dict(block=self.assignment['block'],history=self.assignment['history']))

    def pump(self, wd):
        pass  # The worker must exit before the numerical packet is submitted.



def show_receipt(root,event):
    try:
        ticket=(root/'session.token').read_text('ascii').strip()
        if not re.fullmatch('[A-Za-z0-9_-]{43}',ticket):
            raise ValueError
        data=request('receipt',ticket)
        rows=data['checks']
        if not isinstance(rows,list) or not 1<=len(rows)<=SPEC['turns']:
            raise ValueError
        counts=dict(accepted=0,rejected=0,pending=0,failed=0,delayed=0)
        cosines=[]
        ratios=[]
        for i,row in enumerate(rows):
            if row['turn']!=i:
                raise ValueError
            state=row['state']
            if state in ('accepted','rejected'):
                counts[state]+=1
                if state=='accepted' and row['lag']>0:
                    counts['delayed']+=1
                for name in ('controls','sparse','spk3','engram','all'):
                    metric=row['metrics'][name]
                    cosine,ratio=metric['cosine'],metric['ratio']
                    if not -1<=cosine<=1 or not 1<=ratio<=1e9:
                        raise ValueError
                    cosines.append(cosine)
                    ratios.append(ratio)
            elif state in ('queued','running'):
                counts['pending']+=1
            elif state in ('closed','failed','uploading'):
                counts['failed']+=1
            else:
                raise ValueError
        event('full_checks',total=len(rows),cosine=min(cosines,default=None),
              ratio=max(ratios,default=None),**counts)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,Nope):
        event('checks_unavailable')


def submit_turn(root,ticket,turn,launch,check,event,epoch=None):
    from benchmark import calibrate
    from hashlib import sha256
    check()
    assignment=request(f'turn/{turn}',ticket,body=b'')
    if (not re.fullmatch('[a-f0-9]{32}',assignment['epoch'])
            or (epoch and epoch!=assignment['epoch'])):
        raise Nope('Pilot changed')
    epoch=assignment['epoch']
    folder=root/'pilot-v2'/sha256(ticket.encode('ascii')).hexdigest()/epoch
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/str(turn)
    packet=dest/'packet.bin'
    if assignment['state']=='uploading':
        if not packet.exists():
            if assignment['offset']:
                raise Nope('Cannot replace partially sent packet')
            best=calibrate(folder,launch)['selected']
            if not best:
                raise Nope('No BF16 plan')
            history(folder,ticket,assignment,check)
            dest.mkdir(exist_ok=True)
            save(dest/'plan.json',dict(profile=best,block=assignment['block'],history=assignment['history']))
            trial=launch(dest,SPEC['steps'],best,Pilot(folder,assignment))
            if trial['status']!='ok' or not packet.exists():
                raise Nope('Incomplete local update')
        plan=json.loads((dest/'plan.json').read_text('ascii'))
        best=plan['profile']
        size=packet.stat().st_size
        digest=sha(packet)
        if (best not in PROBES or best=='torch-production' or
                plan['block']!=assignment['block'] or plan['history']!=assignment['history']
                or assignment['profile'] not in (None,best)
                or assignment['sha'] not in (None,digest) or not BASE<size<=LIMIT
                or not 0<=assignment['offset']<size or assignment['offset']%SPEC['part']):
            raise Nope('Saved assignment changed')
        event('upload')
        with packet.open('rb') as f:
            f.seek(assignment['offset'])
            while f.tell()<size:
                check()
                reply=request(f'turn/{turn}/{f.tell()}',ticket,body=f.read(SPEC['part']),
                    headers={'X-Pilot-Epoch':epoch,'X-Packet-Size':str(size),'X-Packet-SHA256':digest,
                             'X-Seneca-Profile':best,'Content-Type':'application/octet-stream'})
                if reply['offset']!=f.tell():
                    raise Nope('Upload position changed')
        if reply['state'] not in ('queued','running','accepted','rejected','failed'):
            raise Nope('Missing verification receipt')
    elif assignment['state'] not in ('queued','running','accepted','rejected','failed'):
        raise Nope('Pilot closed')
    packet.unlink(missing_ok=True)
    event('submitted',steps=turn+1,total=SPEC['turns'])
    return folder


def participate(root,ticket,launch,check,event):
    folder=None
    for turn in range(SPEC['turns']):
        folder=submit_turn(root,ticket,turn,launch,check,event,folder.name if folder else None)
    for index in range(1,SPEC['versions']+1):
        (folder/f'{index}.bin').unlink(missing_ok=True)
    show_receipt(root,event)
