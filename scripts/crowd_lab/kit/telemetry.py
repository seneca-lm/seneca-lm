"""Best-effort local diagnostics. No driver installation or persistent device IDs."""
import ctypes as ct
import os
from pathlib import Path
import math
import statistics
import threading
import time


def nvidia(props):
    # A CUDA mask can reorder cards. Only sample a driver device matched by UUID.
    uuid = str(getattr(props, 'uuid', '') or '')
    if not uuid:
        return None
    lib = ct.CDLL('nvml.dll' if os.name=='nt' else 'libnvidia-ml.so.1')
    handle = ct.c_void_p()
    if lib.nvmlInit_v2()!=0:
        return None
    key = uuid if uuid.startswith(('GPU-','MIG-')) else 'GPU-'+uuid
    if lib.nvmlDeviceGetHandleByUUID(key.encode('ascii'),ct.byref(handle))!=0:
        return None

    def read():
        data={}
        u=(ct.c_uint * 2)()
        if lib.nvmlDeviceGetUtilizationRates(handle,ct.byref(u))==0:
            data['gpu_pct']=u[0]
        for field, name, args, divisor in (
            ('clock_mhz','GetClockInfo',(0,),1),
            ('power_w','GetPowerUsage',(),1000),
            ('limit_w','GetEnforcedPowerLimit',(),1000),
            ('temp_c','GetTemperature',(0,),1),
            ('link_gen','GetCurrPcieLinkGeneration',(),1),
            ('link_width','GetCurrPcieLinkWidth',(),1),
            ('tx_mb_s','GetPcieThroughput',(0,),1000),
            ('rx_mb_s','GetPcieThroughput',(1,),1000),
        ):
            fn=getattr(lib,'nvmlDevice'+name,None)
            x=ct.c_uint()
            if fn and fn(handle,*args,ct.byref(x))==0:
                data[field]=x.value/divisor
        reasons=ct.c_ulonglong()
        flags=getattr(lib,'nvmlDeviceGetCurrentClocksEventReasons',None) or getattr(lib,'nvmlDeviceGetCurrentClocksThrottleReasons',None)
        if flags and flags(handle,ct.byref(reasons))==0:
            data['power_cap_pct']=100*int(bool(reasons.value & 4))
            data['thermal_pct']=100*int(bool(reasons.value & (32|64)))
        return data
    return read


def amd():
    # Match the visible HIP device, not card0 on the host.
    lib=ct.CDLL('libamdhip64.so')
    address=ct.create_string_buffer(64)
    if lib.hipDeviceGetPCIBusId(address,len(address),0)!=0:
        return None
    device=Path('/sys/bus/pci/devices')/address.value.decode('ascii').lower()
    sensors=next((device/'hwmon').glob('hwmon*'),None)
    if not device.is_dir():
        return None

    def read():
        data={}
        for field,root,file,scale in (
            ('gpu_pct',device,'gpu_busy_percent',1),
            ('link_width',device,'current_link_width',1),
            ('clock_mhz',sensors,'freq1_input',1e6),
            ('power_w',sensors,'power1_average',1e6),
            ('limit_w',sensors,'power1_cap',1e6),
            ('temp_c',sensors,'temp1_input',1000),
        ):
            if root:
                try:
                    data[field]=int((root/file).read_text().strip())/scale
                except (OSError,ValueError):
                    pass
        return data
    return read


class Monitor:
    def __init__(self, backend, props):
        self.samples={}
        self.last=0
        self.stop=threading.Event()
        self.thread=None
        try:
            self.read=nvidia(props) if backend=='CUDA' else amd()
        except Exception:
            self.read=None

    def start(self):
        # A reading only at the end of backward can miss busy periods.
        def watch():
            while self.read and not self.stop.is_set():
                self.sample()
                self.stop.wait(1)
        if self.read:
            self.thread=threading.Thread(target=watch,daemon=True)
            self.thread.start()

    def sample(self):
        if not self.read or time.monotonic()-self.last<1:
            return
        self.last=time.monotonic()
        try:
            for field,value in self.read().items():
                if math.isfinite(value):
                    self.samples.setdefault(field,[]).append(value)
        except Exception:
            self.read=None

    def report(self, torch, device):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                return {'samples':0}
        result={k:round(statistics.mean(v),2) for k,v in self.samples.items()}
        result['samples']=max(map(len,self.samples.values()),default=0)
        # Separate pinned host/device transfer probe after training, never in the timer.
        try:
            size=16*1024**2
            host=torch.zeros(size,dtype=torch.uint8,pin_memory=True)
            gpu=torch.empty_like(host,device=device)
            for dst,src,key in [(gpu,host,'h2d_gb_s'),(host,gpu,'d2h_gb_s')]:
                dst.copy_(src,non_blocking=True)
                torch.cuda.synchronize()
                start=time.monotonic()
                for _ in range(8):
                    dst.copy_(src,non_blocking=True)
                torch.cuda.synchronize()
                result[key]=round(8*size/(time.monotonic()-start)/1e9,2)
        except Exception:
            pass
        return result
