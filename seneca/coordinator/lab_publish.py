"""Export opt-in fixed comparisons. The public file never contains a private report."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

from seneca.coordinator.lab_intake import STUDY


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('measurement')
    return value


def public_result(report):
    """Build from allowlisted fields of the server evaluator, never from probe data."""
    if (report['study'] != STUDY or report['state'] != 'complete'
            or report['verdict'] != 'both_pass' or 'diagnostic' in report
            or sorted(item['steps'] for item in report['cases']) != [24, 600]):
        raise ValueError('incomplete')
    hw = report['hardware']
    gpu = re.fullmatch(r'(RTX|RX|W|R|A|L)([0-9]{2,4})(TI|XTX|XT|SUPER)?', hw['gpu'])
    if not gpu or hw['platform'] not in ('Windows', 'Linux'):
        raise ValueError('hardware')
    family, model, suffix = gpu.groups()
    label = family + (' ' if family in ('RTX', 'RX') else '') + model
    if suffix:
        label += ' ' + ('Ti' if suffix == 'TI' else suffix)
    result = dict(gpu=label, os=hw['platform'], backend={'CUDA':'CUDA','ROCM':'ROCm'}[hw['backend']],
                  kernel={'fla':'FLA','torch':'Torch'}[hw['kernel']])
    cases = []
    for row in sorted(report['cases'], key=lambda x:x['steps'], reverse=True):
        p = row['participant']
        execution = row['execution']
        if (row['passed'] is not True or row.get('pending') or type(row['steps']) is not int
                or type(row['serial']) is not bool or type(p['compiled']) is not bool
                or type(row['checkpointed']) is not int or not 0 <= row['checkpointed'] <= 28
                or execution['protocol'] != 2 or type(execution['chunk']) is not int
                or not 1 <= execution['chunk'] <= 8192):
            raise ValueError('plan')
        cases.append(dict(steps=row['steps'], tok_s=round(number(p['tok_s'], 1, 1_000_000)),
                          reserved_gib=round(number(p['reserved_gib'], .01, 1024), 2),
                          next_token_ce=round(number(p['ce'], .0001, 100), 4),
                          cosine=round(number(row['cosine'], .5, 1), 6),
                          norm_ratio=round(number(row['ratio'], 1, 4), 5), passed=True,
                          compiled=p['compiled'], serial=row['serial'],
                          checkpointed=row['checkpointed'], chunk=execution['chunk']))
    for field in ('serial', 'compiled', 'checkpointed', 'chunk'):
        if cases[0][field] == cases[1][field]:
            result[field] = cases[0].pop(field)
            cases[1].pop(field)
    result['cases'] = cases
    return result


def append_summary(target: Path, summary):
    source = target.read_bytes()
    public = json.loads(source)
    if (public['model'], public['precision'], public['reference']) != (
            'Crowd-v1.7', 'BF16', 'Radeon AI PRO R9700'):
        raise ValueError('wrong public study')
    if summary in public['results']:
        return  # Idempotent after a lost commit, or an identical approved result.
    public['results'].append(summary)
    public['date'] = datetime.now(timezone.utc).date().isoformat()
    raw = (json.dumps(public, ensure_ascii=True, allow_nan=False, indent=2) + '\n').encode()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        tmp.chmod(target.stat().st_mode & 0o777)
        if target.read_bytes() != source:
            raise OSError('snapshot changed')
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def publish_ready(store, target):
    """Single CPU worker. A failed write is retried before the next cleanup."""
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        ready = db.execute("""
            SELECT j.id,j.sha FROM jobs j JOIN lab_publication p ON j.id=p.id AND p.sha=j.sha
            WHERE j.state='complete' AND p.state='pending' AND p.policy='summary-v1'
              AND j.pos=j.total AND j.total>0 ORDER BY j.changed
        """).fetchall()
        for key, sha in ready:
            path = store.path(key) / 'report.json'
            try:
                report = json.loads(path.read_bytes())
                if report['receipt'] != sha[:12]:
                    raise ValueError('wrong upload')
                summary = public_result(report)
            except (TypeError, KeyError, ValueError, OverflowError):
                state = 'withheld'
            else:
                append_summary(target, summary)
                state = 'published'
            db.execute("UPDATE lab_publication SET state=? WHERE id=?", (state,key))
            print('Benchmark summary',state,flush=True)
