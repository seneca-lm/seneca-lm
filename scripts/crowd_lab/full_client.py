"""Fixed SENECA API. The offline GPU process receives only checked numeric packets."""
import json
import re
import shutil
import urllib.error
import urllib.request

from full_wire import SPEC, BASE, LIMIT, weight
from online import save
from protocol import RUN, sha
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


def participate(root, ticket, launch, check, event):
    from benchmark import calibrate
    # A new ticket must never resume another participant's partially sent update.
    from hashlib import sha256
    folder = None
    for turn in range(SPEC['turns']):
        check()
        assignment = request(f'turn/{turn}',ticket,body=b'')
        epoch = assignment['epoch']
        if not re.fullmatch('[a-f0-9]{32}',epoch) or (folder and epoch != folder.name):
            raise Nope('Pilot changed')
        folder = root/'pilot-v1'/sha256(ticket.encode('ascii')).hexdigest()/epoch
        folder.mkdir(parents=True,exist_ok=True)
        version = assignment['accepted']
        dest = folder/str(turn)
        packet = dest/'packet.bin'
        if version is None:
            if not packet.exists():
                if assignment['offset']:
                    raise Nope('Cannot replace partially sent packet')
                best = calibrate(folder,launch)['selected']
                if not best:
                    raise Nope('No BF16 plan')
                history(folder,ticket,assignment,check)
                trial = launch(dest,8,best,Pilot(folder,assignment))
                if trial['status']!='ok' or not packet.exists():
                    raise Nope('Incomplete local update')
            size = packet.stat().st_size
            digest = sha(packet)
            if assignment['sha'] not in (None,digest) or not BASE < size <= LIMIT:
                raise Nope('Saved packet changed')
            event('upload')
            with packet.open('rb') as f:
                f.seek(assignment['offset'])
                while f.tell()<size:
                    check()
                    reply = request(f'turn/{turn}/{f.tell()}',ticket,body=f.read(SPEC['part']),
                                    headers={'X-Pilot-Epoch':epoch,'X-Packet-Size':str(size),'X-Packet-SHA256':digest,
                                             'Content-Type':'application/octet-stream'})
                    if reply['offset']!=f.tell():
                        raise Nope('Upload position changed')
                    version = reply['accepted']
        lag = version-1-assignment['base']
        event('exchange',lag=lag,weight=weight(lag))
        packet.unlink(missing_ok=True)
    for index in range(1,SPEC['versions']+1):
        (folder/f'{index}.bin').unlink(missing_ok=True)
