"""Frozen workload for the private SENECA comparison."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
LEGACY_RELEASE = '9cea61090176e93e5b2a607641066f00fa8f1bdc'
RELEASE = 'eed9b81f6b3ca66ec1d5864fc4dea9c314aa2677'
OVERLAY = '1f7dcef28d1072bb43b8c5af6157f8c81cbd7761'
REV = '1513f2fcbd5cfaee6c06dc316d16e739dfc2e1e9'
DATA = '5703d58ed8a8209c459d041402de00a10e3e66d4'
SHORT = 'c83da6cd4d1a1ef2e69b211f66f4413489d62535ae31acd053ca648f1945ae90'
INPUT = '63bcc32d35d0dd77ac3cfd26bed0e345db831e7ccdb20a2fb92b80890a2c093f'
FILES = {
    'model_bf16.safetensors': (1322098554,'76dd9c2759ea7884e7354eb3b54559598d803cabf190067ce0fe22bb20c44677'),
    'engram_bf16.safetensors': (699999320,'e6b394596ff57f698e0e7dfd201fe2abb33ad65d1e3703586adf6c1cc4c7f52a')
}
CASES = ('fla-bf16',)
STEPS = (24,600)
N = 32768
RUN = 'seneca-v17-fla-exact-24-600-v1'
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(4<<20), b''):
            h.update(buf)
    return h.hexdigest()
def check_kit():
    for line in (ROOT/'SHA256SUMS').read_text(encoding='ascii').splitlines():
        digest, name = line.split('  ',1)
        if sha(ROOT/name) != digest:
            raise ValueError('Changed benchmark file. Please extract a fresh copy.')

def verify_windows(path):
    windows = path.read_bytes()
    if len(windows) != 600*2*4097*2 or hashlib.sha256(windows).hexdigest() != INPUT or hashlib.sha256(windows[:24*2*4097*2]).hexdigest() != SHORT:
        raise ValueError('Wrong test data. Extract a clean copy.')

def verify(cache):
    check_kit()
    for name,(size,digest) in FILES.items():
        path = cache/name
        if not path.is_file() or path.stat().st_size != size or sha(path) != digest:
            raise ValueError('Missing or damaged checkpoint file '+name)
