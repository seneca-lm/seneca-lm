"""One fixed task for all peers. Only the local execution plan varies."""
import re
from protocol import RUN, REV, RELEASE, DATA, INPUT, STEPS

PLAN = dict(model=REV, client=RELEASE, dataset=DATA, windows=INPUT, steps=list(STEPS),
            seed=30, context=4096, batch=2, accumulation=8, precision='bf16',
            optimizer='adamw8bit', lr=0.0001, warmup=10, density=0.0625, protocol=2)

def hardware(name,backend):
    match=re.search(r'(rtx|rx|w|r|a|l)\s*(\d{2,4})\s*(ti|xtx|xt|super)?',name.lower())
    return ''.join(match.groups('')).upper() if match else ('NVIDIA' if backend=='CUDA' else 'AMD')

def check_event(event):
    """Fixed-schema numeric diagnostics only. No exception messages or filenames."""
    fields={'run','n','status','phase','steps','capacity_mib','budget_mib','peak_mib',
            'gpu','backend','platform','kernel','elapsed_s','serial','resident','ckpt','chunk'}
    if not isinstance(event,dict) or set(event)!=fields:
        raise ValueError('Unexpected diagnostic fields')
    if (event['run']!=RUN or type(event['n']) is not int or event['n'] not in STEPS
            or event['status'] not in ('oom','time_limit','failed','dependency','low_budget',
                'needs_adam8','kernel_fallback','grad_error','runtime_exit')
            or event['phase'] not in ('startup','model','compile','optimizer','forward_backward','encode')
            or event['platform'] not in ('Linux','Windows') or event['backend'] not in ('CUDA','ROCM')
            or event['kernel'] not in ('torch','fla','auto') or type(event['serial']) is not bool
            or not isinstance(event['gpu'],str)
            or not re.fullmatch(r'(?:RTX|RX|W|R|A|L)\d{2,4}(?:TI|XTX|XT|SUPER)?|NVIDIA|AMD',event['gpu'])):
        raise ValueError('Unknown diagnostic')
    for k,upper in [('steps',event['n']),('capacity_mib',1000000),('budget_mib',event['capacity_mib']),
                    ('peak_mib',1000000),('elapsed_s',14400),('resident',20),('ckpt',28),('chunk',8192)]:
        if type(event[k]) is not int or not 0<=event[k]<=upper:
            raise ValueError('Invalid diagnostic measurement')
    if event['capacity_mib']==0:
        raise ValueError('Missing GPU memory')
    return event
