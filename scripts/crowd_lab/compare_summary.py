"""Read the private comparison DB locally. No network, writes or individual reports."""
import argparse
import collections
import json
from pathlib import Path
import sqlite3
import statistics
import time
from contextlib import closing


def summarize(reports):
    groups = collections.defaultdict(list)
    for entry in reports:
        if entry['protocol'] != 'compare-4.5-v1':
            continue
        rows = entry['runs']
        a,b = rows['before'],rows['after']
        source = 'Triton present' if a['triton'][0].isdigit() else 'no Triton'
        common = (a['gpu'], a['platform'], entry['mode'], source)
        if 'control' in rows:
            groups[(*common,'whole setup')].append(b['tok_s']/a['tok_s'])
            groups[(*common,'Torch vs Torch')].append(rows['control']['tok_s']/a['tok_s'])
        control = rows.get('control',a)
        plan = ('serial','resident','head','ckpt','chunk','loss_ckpt','attention','offload','compiled')
        label = 'FLA vs Torch' if all(b[k]==control[k] for k in plan) else 'different plans'
        groups[(*common,label)].append(b['tok_s']/control['tok_s'])
    return [(key,len(ratios),statistics.median(ratios)) for key,ratios in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database',type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows = db.execute('SELECT payload FROM comparisons WHERE created>=?',(time.time()-30*86400,))
        groups = summarize(json.loads(payload) for payload, in rows)
    print('Last 30 days. Counts include repeat reports. Self-reported timings.')
    for group,n,ratio in groups:
        print(' | '.join(group),f' | n={n} | median {ratio:.2f}x ({100*(ratio-1):+.1f}%)')


if __name__=='__main__':
    main()
