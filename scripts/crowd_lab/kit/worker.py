"""One isolated benchmark process. No client entry point, network or task lease."""
import sys, os, time, shutil, json, traceback, importlib.metadata as md, re, math
from pathlib import Path
from contextlib import nullcontext
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import ROOT, CASES, STEPS, INPUT, SHORT, REV, RELEASE, DATA, RUN
from sketch import measure
from study import hardware
from live_view import publish as send_frame, rate
from lab_attention import Attention
from profiles import PROBES, TRIAL, COMPARE, settings, FP32, precision, mps_plan

progress = dict(phase='startup',steps=0)
plan = {}
dispatch = Attention()

def publish(*args):
    send_frame(*args, **dispatch.fields())

def reserved_bytes(torch):
    if plan['backend']=='CPU':
        import psutil
        return psutil.Process().memory_info().rss
    if plan['backend']=='MPS':
        return torch.mps.driver_allocated_memory()
    return torch.cuda.memory_reserved()


def synchronize(torch, device):
    if device.type=='cuda':
        torch.cuda.synchronize()
    elif device.type=='mps':
        torch.mps.synchronize()


def snapshot(out):
    if not plan:
        return
    import torch
    publish(progress['phase'], progress['steps'], reserved_bytes(torch)/2**30)
    save_progress(out)

def save_progress(out):
    temp=out/'progress.tmp'
    temp.write_text(json.dumps({**plan,**progress}),encoding='utf-8')
    temp.replace(out/'progress.json')

def failure(reason):
    peak = plan.get('peak_mib',0)
    try:
        import torch
        if torch.cuda.is_initialized():
            peak = max(peak,int(torch.cuda.max_memory_reserved()/2**20))
    except Exception:
        pass
    return {**plan,**progress,'status':reason,'peak_mib':peak}

def restrict(event,args):
    if event in ('socket.connect','socket.bind','socket.sendto','socket.getaddrinfo','socket.gethostbyname'):
        if event.startswith('socket.get') or args[0].family in (2,10,23):
            raise PermissionError("Offline test worker")

def version(package):
    try:
        v = md.version(package)
        return v if re.fullmatch(r'[A-Za-z0-9+._-]{1,60}',v) else 'unknown'
    except md.PackageNotFoundError:
        return 'absent'

def device_check(props, backend):
    """Local match only. Never log or store the raw GPU identifier."""
    import hashlib
    import ctypes
    identity = getattr(props, 'uuid', None)
    if not identity or not str(identity).lower().removeprefix('gpu-').strip('0-'):
        # Some ROCm builds expose no UUID. Match device zero by PCI address.
        if backend != 'ROCM':
            raise RuntimeError('No GPU identifier available')
        hip = ctypes.CDLL('libamdhip64.so')
        buf = ctypes.create_string_buffer(64)
        if hip.hipDeviceGetPCIBusId(buf, len(buf), 0) or not buf.value:
            raise RuntimeError('No GPU address available')
        identity = buf.value.decode('ascii')
    return hashlib.sha256((os.environ['SENECA_PAIR_KEY'] + str(identity)).encode()).hexdigest()


def run(case,cache,out,n):
    import torch
    import numpy as np
    portable = case in ('torch-cpu','torch-mps')
    if portable:
        import psutil
        backend = 'CPU' if case=='torch-cpu' else 'MPS'
        if backend=='MPS' and not torch.backends.mps.is_available():
            return dict(status='no_gpu')
        if psutil.virtual_memory().available < 20*2**30:
            return dict(status='low_budget')
        d = torch.device(backend.lower())
    else:
        if not torch.cuda.is_available():
            return dict(status='no_gpu')
        backend = 'ROCM' if torch.version.hip else 'CUDA'
        name = torch.cuda.get_device_name(0).lower()
        if torch.cuda.device_count()!=1:
            return dict(status='unexpected_gpu')
        d = torch.device('cuda',0)
    experiment=out/'tuning.json'
    spec=json.loads(experiment.read_text('ascii')) if experiment.exists() else None
    optimizing=spec is not None and spec['mode']=='candidate'
    mode=spec['mode'] if spec else None
    if n==COMPARE or spec is not None:
        try:
            pair = device_check(torch.cuda.get_device_properties(0), backend)
        except (OSError, AttributeError, RuntimeError, KeyError):
            return dict(status='identity_unavailable')
        if n!=COMPARE and pair!=os.environ.get('SENECA_EXPECT_PAIR'):
            return dict(status='failed')
    bf = precision(case)=='bf16'
    if not bf and not portable:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    kind = 'auto'
    dtype = torch.bfloat16 if bf else None
    if bf and not torch.cuda.is_bf16_supported():
        return dict(status='no_bf16')
    total=(psutil.virtual_memory().total if portable else torch.cuda.get_device_properties(0).total_memory)/2**30
    gpu=backend if portable else hardware(name,backend)
    plan.update(run=RUN,n=n,capacity_mib=int(total*1024),budget_mib=0,peak_mib=0,
                gpu=gpu,platform='macOS' if sys.platform=='darwin' else 'Windows' if os.name=='nt' else 'Linux',backend=backend,
                kernel=kind,serial=False,resident=0,ckpt=0,chunk=0)
    snapshot(out)
    import client as c
    legacy = n==8 or mode=='legacy'
    if c.CLIENT_VERSION != ('4.49' if legacy else '4.60'):
        raise ValueError('Unexpected trainer version')
    from crowdgpt.client.transfer import delta_codec,delta_encode,spk3,weights
    kind = 'fla' if bf and version('fla-core')=='0.6.2' and c.crowd_v17._v17_fla_compatible_for_device(d) else 'torch'
    if case!='auto-bf16':
        if case.startswith('fla-') and kind!='fla':
            return dict(status='dependency' if n in STEPS else 'unavailable')
        kind=case.split('-')[0]
    c.device_state.train_backend = backend
    c.device_state.train_device = d
    cap = (psutil.virtual_memory().available/2**30 - 2 if backend=='CPU'
           else c.vram_budget.install_hard_vram_cap(d))
    if not cap:
        return dict(status='low_budget')
    if backend=='CPU':
        budget=cap
    else:
        c.vram_budget.auto_detect_vram_budget()
        budget=min(c.device_state.memory_config['ram_gb'],cap)
    if 'SENECA_DESKTOP_CAP' in os.environ:
        limit = float(os.environ['SENECA_DESKTOP_CAP'])
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError('Bad VRAM limit')
        budget = min(budget, limit)
        if backend=='MPS':
            torch.mps.set_per_process_memory_fraction(budget/cap)
        elif not portable:
            torch.cuda.set_per_process_memory_fraction(min(cap,limit,total)/total, d)
        c.vram_budget.apply_vram_override(budget)
    c.device_state.memory_config['ram_gb']=budget
    # 4.60 plans the tuned workload. Keep fixed plans for a controlled
    # comparison, the old 8-step protocol and explicit low-memory retries.
    if case=='auto-bf16':
        case=kind+'-tuned'
    mps_safe = backend=='MPS' and os.environ.get('SENECA_MPS_SAFE')=='1'
    policy=settings(case,budget,total,gpu,backend,legacy=legacy or mode=='live' or mps_safe)
    if mode=='native':
        policy=dict(serial=False,compile=True,chunk=None,ckpt=None)
    if mode=='live':
        policy['compile']=spec['compiled']
    if optimizing:
        if int(budget*1024)<spec['required_mib']:
            return dict(status='oom')
        policy.update(serial=spec['serial'],chunk=spec['chunk'])
    if case.endswith('-lean'):
        c.device_state.memory_config['ram_gb']=budget*0.78
    plan.update(kernel=kind,budget_mib=int(budget*1024),serial=policy['serial'])
    device_name = backend if portable else f'GPU {gpu}'
    print(f"{device_name}, usable {budget:.2f} GiB, {'BF16' if bf else 'FP32'}, DeltaNet {kind}",flush=True)
    delta_codec._SERVER_CODEC.update(codec='sparse',frac=0.0625,engram_codec='q4')
    torch.manual_seed(7)
    exchange=(out/'base.bin').exists()
    offset=0
    pilot=(out/'pilot.json').exists()
    if pilot:
        import full_gpu
        block=json.loads((out/'pilot.json').read_text('ascii'))['block']
        windows=full_gpu.window_indices(block,n)
    precise = pilot and n==LONG['steps'] and os.environ.get('SENECA_ASYNC_HOST_ADAM')=='1'
    if exchange:
        import exchange_gpu
        block=int((out/'block').read_text('ascii'))
        offset=2*4097*2*(16+block*n)
    if pilot:
        steps = np.memmap(ROOT/'windows.bin', dtype='<u2', mode='r', shape=(600,2,4097))[list(windows)].astype(np.int64)
    else:
        steps = np.fromfile(ROOT/'windows.bin',dtype='<u2',count=n*2*4097,offset=offset).astype(np.int64).reshape(n,2,4097)
    batches = torch.from_numpy(steps)
    num_oom = 0
    def emit(k,m):
        nonlocal num_oom
        if 'OOM detected' in str(m):
            num_oom += 1
            progress.setdefault('first_oom',progress['phase'])
        print(m,flush=True)
    if backend=='MPS':
        opt,forced = mps_plan(c,policy)
        print('MPS |', 'serial fallback' if mps_safe else 'live planner', opt, flush=True)
    else:
        opt = 'adamw32' if portable else 'adamw8bit'
        forced = portable or c.placement._cohort_predegrade(2,c.batch_sizing.recommend_batch_size_v17(4096,force_mode=opt))
    forced = forced or policy['serial']
    width = 2 if bf else 4
    offload = not portable and c.offload_plan.decide(backend,d,opt,2,4096,width,emit)
    if forced and offload and not policy['serial'] and not legacy and mode!='live':
        estimate=c.batch_sizing.recommend_batch_size_v17(4096,force_mode=opt,offload=True)
        forced=c.placement._cohort_predegrade(2,estimate)
    if optimizing and offload:
        return dict(status='failed')
    # The wire report uses the trainer's policy. Live events show its SDPA backend.
    attention = dispatch.select(torch,c,d,bf,dtype,emit)
    progress['phase'] = 'model'
    snapshot(out)
    # Live FP32 cohorts disable BF16 activation compression. The frozen
    # 4.49 controls predate this argument and must never receive it.
    mps_args = dict(allow_bf16_saved_acts=False) if backend=='MPS' and not mps_safe else {}
    model = c.crowd_v17.CrowdV17(backend,d,deltanet_kernel=kind,bs=2,sl=4096,
                gpu_layers=0 if optimizing or backend=='CPU' else None,
                u8_override=opt=='adamw8bit',act_bytes_override=width,force_head_cpu=forced,optim_offload=offload,
                **mps_args)
    if optimizing:
        from placement_test import place
        place(model,spec)
    if policy['serial']:
        model.serial_cohort_rows=True
        model.loss_chunk_hint=min(model.loss_chunk_hint,policy['chunk'])
    if policy['ckpt'] is not None:
        model.use_ckpt=True
        model.ckpt_blocks=policy['ckpt']
        model.use_loss_ckpt=True
    plan.update(resident=int(model.gpu_layers),ckpt=int(model.ckpt_blocks),serial=bool(model.serial_cohort_rows))
    iw = weights._load_safetensors_flat(cache/'model_bf16.safetensors',spk3.MODEL)
    table = model.engram.table.weight
    ie = weights._load_safetensors_flat(cache/'engram_bf16.safetensors',table.numel(),'engram')
    if not c.config.ENGRAM_ACTIVE or iw.dtype != torch.bfloat16 or ie.dtype != iw.dtype:
        raise ValueError('Snapshot mismatch')
    if pilot:
        iw,ie=full_gpu.replay(out,iw,ie)
    with torch.no_grad():
        model.load_base_weights(iw)
        table.copy_(ie.view_as(table))
    if exchange:
        controls=exchange_gpu.load_controls(out,model,spk3)
    model.train()
    serial = bool(getattr(model,'serial_cohort_rows',False))
    synchronize(torch,d)
    start = time.monotonic()
    progress['phase'] = 'compile'
    snapshot(out)
    compiled = policy['compile'] and bool(c.compiling._apply_block_compile(model,1 if serial else 2,4096,(bf,dtype),emit))
    synchronize(torch,d)
    compile_s = time.monotonic()-start
    progress['phase'] = 'optimizer'
    snapshot(out)
    if precise:
        # A fresh worker replays the same block. Keep master parameters,
        # gradients and both Adam moments in RAM (16 bytes per parameter).
        import psutil
        if psutil.virtual_memory().available < 16*full_gpu.MODEL + 2*2**30:
            print('Async | Insufficient free system RAM for the FP32 retry.',flush=True)
            return dict(status='retry_memory')
        model.optim_offload=True
        opt='adamw32'
        print('Async | Using FP32 Adam state in system RAM.',flush=True)
    ob,oe = c.adamw._build_optimizers(model,lr=1e-4,force_mode=opt,force_lr=True)
    if not portable and not precise and not any('8bit' in type(o).__name__ for o in ob.opts):
        return dict(status='needs_adam8')
    if pilot and not precise:
        full_gpu.protect_controls(ob.opts, n, spk3.MAX_CONTROL_SIZE,
                                  gpu=gpu,backend=backend,case=case,budget=budget)
    warmup=1 if exchange or pilot else 10
    guard = c.guard._NonFiniteGuard(warmup_steps=warmup,base_lr=1e-4,eng_lr=1e-4)
    class Fixed(c.degrade_ladder.DegradeLadder):
        def step_down(self,emit):
            return False
    ladder = Fixed(model,allow_cpu_fallback=False)
    if policy['chunk']:
        ladder.loss_chunk=policy['chunk']
    plan.update(chunk=ladder.loss_chunk)
    print(f"Plan resident={model.gpu_layers}/20, head_gpu={model.head_on_gpu}, serial={serial}, "
          f"checkpointed={model.ckpt_blocks}/28, loss chunk={ladder.loss_chunk}",flush=True)
    times,ce,objective,alloc,reserved = [],[],[],[],[]
    monitor=None
    if spec and n==COMPARE:
        from telemetry import Monitor
        monitor=Monitor(backend,torch.cuda.get_device_properties(0))
    for w in range(n//8):
        prefix = []
        if monitor and w==1:
            monitor.start()
        synchronize(torch,d)
        if not portable:
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for seq in batches[w*8:w*8+8]:
            progress['phase'] = 'forward_backward'
            if not progress['steps']:
                snapshot(out)
            elif progress['steps']%8==0:
                # Preserve the exact diagnostic schema independently of live output.
                save_progress(out)
            trace = len(ce)==7 and n>8
            with dispatch.warmup(torch) if trace else nullcontext():
                loss,_ = c.trainstep._train_step(model,seq[:,:-1],seq[:,1:],4096,bf,dtype,
                                                 1/8,False,ladder,emit,window=prefix)
            dispatch.check_policy()
            if trace:
                print('Attention kernel:',dispatch.current(),flush=True)
            obj,ntp = c.trainstep._step_metrics(model,loss)
            objective.append(float(obj))
            ce.append(float(ntp))
            progress['steps'] = len(ce)
            del loss
            print('Microstep',len(ce),'/',n,'  CE',round(ce[-1],5),flush=True)
            if len(ce)%8:
                publish('training',len(ce),reserved_bytes(torch)/2**30,
                        rate(len(ce),times,time.monotonic()-start),ce[-1])
        progress['phase'] = 'optimizer'
        if not guard.step(model,ob,oe,emit) or guard.skipped or guard.applied != w+1:
            return dict(status='grad_error')
        synchronize(torch,d)
        times.append(time.monotonic()-start)
        if portable:
            reserved.append(reserved_bytes(torch)/2**20)
            alloc.append(reserved[-1])
        else:
            alloc.append(torch.cuda.max_memory_allocated()/2**20)
            reserved.append(torch.cuda.max_memory_reserved()/2**20)
        plan['peak_mib']=max(plan['peak_mib'],int(reserved[-1]))
        if any(abs(float(p['lr'])-1e-4*min(w+1,warmup)/warmup)>1e-10 for o in ob.opts for p in o.param_groups):
            raise ValueError('LR mismatch')
        if model.deltanet_kernel != kind or (kind=='fla' and c.crowd_v17._FLA_DELTANET_FAILED) or not any(
                isinstance(m,c.crowd_v17._v17_GatedDeltaNetAttention) and m.deltanet_kernel==kind
                for m in model.modules()):
            return dict(status='kernel_fallback')
        if num_oom:
            return dict(status='oom')
        print('Window',w+1,round(65536/times[-1]),'tok/s',flush=True)
        publish('training',len(ce),reserved_bytes(torch)/2**30,rate(len(ce),times),ce[-1])
    if not all(map(math.isfinite,ce+objective)):
        return dict(status='grad_error')
    if n in (TRIAL,COMPARE) or exchange or pilot:
        if exchange:
            progress['phase']='exchange'
            snapshot(out)
            del ob,oe,guard,prefix
            exchange_gpu.finish(out,model,controls,iw,ie,ROOT,ladder.loss_chunk)
        if pilot:
            progress['phase']='encode'
            snapshot(out)
            fields=dict(taskId='seneca-pilot',loss=sum(ce)/n,localSteps=n,tokensProcessed=n*8192)
            extra=dict(controlCodec=spk3.TAG, actualSteps=n, crossCheckUsed=False)
            from crowdgpt.client.transfer import spk2
            with full_gpu.constant_centroids(spk2,n):
                path,_,_=delta_encode.encode(model,iw,ie.view_as(table),fields,extra,emit)
            try:
                full_gpu.strip_container(path,out,n)
            except full_gpu.CentroidOutlier:
                if n!=LONG['steps'] or precise:
                    raise
                print('Async | SPK2 centroid exceeded the limit. Discarding the update.',flush=True)
                return dict(status='centroid_outlier')
            finally:
                Path(path).unlink(missing_ok=True)
        first=0 if n==8 else 1
        if n==COMPARE:
            import hashlib
            if monitor:
                plan.update(diagnostics=monitor.report(torch,d),
                            block_ids=sorted(model.gpu_layer_set),
                            placement_case=case,client_mode=spec['mode'])
            try:
                import triton
                triton_version = triton.__version__
            except Exception:
                triton_version = 'unavailable'
            plan.update(pair=pair,torch=version('torch'),bits=version('bitsandbytes'),
                        triton=triton_version,fla=version('fla-core'),
                        input_sha256=hashlib.sha256(steps.astype('<u2').tobytes()).hexdigest(),
                        window_s=times[1:],window_ce=[sum(ce[i:i+8])/8 for i in range(8,n,8)])
        plan.update(ckpt=int(model.ckpt_blocks),chunk=ladder.loss_chunk,serial=bool(model.serial_cohort_rows))
        return dict(**plan,status='ok',steps=n,precision='bf16' if bf else 'fp32',
                    tok_s=round((n-first*8)*8192/sum(times[first:]),2),
                    ce=sum(ce[first*8:])/(n-first*8),compiled=compiled,head=bool(model.head_on_gpu),
                    loss_ckpt=bool(model.use_loss_ckpt),attention=attention,offload=bool(model.optim_offload),
                    compile_s=round(compile_s,3),warmup_s=round(times[0],3),seconds=round(sum(times),3))
    progress['phase'] = 'encode'
    snapshot(out)
    print('Encoding the test update for private evaluation.',flush=True)
    start = time.monotonic()
    fields = dict(taskId='isolated-falcon',loss=sum(ce)/n,localSteps=n,tokensProcessed=n*8192)
    extra = dict(controlCodec=spk3.TAG,paradigm='backprop',deltaSchema='embproj1',dilocoInner=0,
        optimizerSteps=guard.applied,accum=8,crossCheckUsed=True,actualSeed=30,actualSteps=n,actualBatchSize=2,
        declaredBatchSize=2,oomDownscales=0,lastLoss=ce[-1],lossSamples=n)
    path,size,_ = delta_encode.encode(model,iw,ie.view_as(table),fields,extra,emit)
    enc_s = time.monotonic()-start
    try:
        norm, vector, update_sha256 = measure(path,spk3)
        shutil.move(path,out/'local.gz')
    finally:
        Path(path).unlink(missing_ok=True)
    return dict(status='ok',gpu=gpu,platform='macOS' if sys.platform=='darwin' else 'Windows' if os.name=='nt' else 'Linux',backend=backend,torch=version('torch'),bits=version('bitsandbytes'),
        execution=dict(capacity_mib=plan['capacity_mib'],budget_mib=plan['budget_mib'],chunk=ladder.loss_chunk,protocol=2),
        triton=version('triton-windows' if os.name=='nt' else
                       'triton-rocm' if backend=='ROCM' and version('triton-rocm')!='absent' else 'triton'),fla=version('fla-core'),
        attention=attention,compiled=compiled,compile_s=compile_s,serial=serial,ckpt=int(model.ckpt_blocks),head=bool(model.head_on_gpu),
        resident=int(model.gpu_layers),loss_ckpt=bool(model.use_loss_ckpt),seconds=times,allocated=alloc,
        reserved=reserved,ce=ce,objective=objective,encode_s=enc_s,norm=norm,packet_bytes=size,
        update_sha256=update_sha256,run=RUN,n=n,model=REV,data=DATA,client=RELEASE,
        input_sha256=SHORT if n==24 else INPUT, kernel=kind,precision='bf16')

if __name__ == '__main__':
    case,cache,out,count = sys.argv[1:]
    from full_wire import LONG
    n = int(count)
    pilot = (Path(out)/'pilot.json').exists()
    controls = (Path(out)/'base.bin').exists()
    experiment=Path(out)/'tuning.json'
    if experiment.exists():
        from placement_test import validate
        validate(json.loads(experiment.read_text('ascii')),n,case,pilot=pilot)
    if (case not in (*PROBES,*FP32,'auto-bf16') or n not in (*STEPS,TRIAL,COMPARE,8,LONG['steps'])
            or (case in FP32 and n not in (TRIAL,LONG['steps']))
            or (n==COMPARE and ((not experiment.exists() and case not in ('fla-tuned','torch-tuned')) or not os.environ.get('SENECA_PAIR_KEY')))
            or ((n in STEPS or pilot) and case=='torch-production')
            or (n in (8,LONG['steps']))!=(pilot or controls) or (controls and (pilot or n!=8))):
        raise ValueError('Unexpected test')
    sys.argv = ['worker.py']
    out = Path(out)
    sys.addaudithook(restrict)
    try:
        with dispatch.stack:
            result = run(case,Path(cache),out,n)
    except Exception as exc:
        traceback.print_exc()
        msg = str(exc).lower()
        reason = 'oom' if 'out of memory' in msg or 'outofmemory' in type(exc).__name__.lower() else (
            'dependency' if isinstance(exc,ImportError) else 'failed')
        if type(exc).__name__=='CohortKernelAbort':
            reason = 'kernel_fallback'
        elif (dispatch.forced and progress['phase'] in ('compile','forward_backward','optimizer')
                and ('cudnn' in msg or 'no available kernel' in msg or 'no viable backend' in msg)):
            reason = 'attention_retry'
        result = dict(status=reason)
    if result['status']!='ok':
        if 'first_oom' in progress and result['status']!='attention_retry':
            result = dict(status='oom')
            progress['phase'] = progress.pop('first_oom')
        result = failure(result['status'])
    if n==COMPARE and result['status']!='ok':
        result.pop('pair',None)
    (out/'result.json').write_text(json.dumps(result,allow_nan=False))
