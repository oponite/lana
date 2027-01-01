"""Wall-clock synchronization and sampled process-tree RSS; no estimated timings."""
import os
import threading
import time
import numpy as np
import psutil
import torch
from baseline.transformer import sync

class Memory:
    def __init__(self,device="cpu"):
        self.device=device;self.gpu_peak=0;self.driver_peak=0
    def __enter__(self):
        self.stop=threading.Event(); self.peak=0
        def sample():
            while not self.stop.is_set():
                try:
                    root=psutil.Process(os.getpid())
                    self.peak=max(self.peak,sum(p.memory_info().rss for p in [root]+root.children(recursive=True) if p.is_running()))
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
                if self.device=="mps":
                    self.gpu_peak=max(self.gpu_peak,torch.mps.current_allocated_memory())
                    self.driver_peak=max(self.driver_peak,torch.mps.driver_allocated_memory())
                self.stop.wait(.002)
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start()
        return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join()

def cpu_time():
    root=psutil.Process(os.getpid())
    total=0
    for process in [root]+root.children(recursive=True):
        try:
            c=process.cpu_times();total+=c.user+c.system
        except psutil.NoSuchProcess: pass
    return total

def timed(fn,device='cpu',repeats=15,warmups=3,units=1):
    for _ in range(warmups): fn();sync(device)
    samples=[]; cpu=[]
    if device=="cuda":torch.cuda.reset_peak_memory_stats()
    # Memory polling contends for Python's GIL, so sample it in separate calls.
    for _ in range(repeats):
        c=cpu_time(); sync(device); start=time.perf_counter_ns()
        fn();sync(device)
        samples.append((time.perf_counter_ns()-start)/1e6)
        cpu.append((cpu_time()-c)*1000)
    with Memory(device) as memory:
        for _ in range(3):fn();sync(device)
    return dict(sampled_gpu_allocation_peak_bytes=memory.gpu_peak if device=="mps" else torch.cuda.max_memory_allocated() if device=="cuda" else None,
                sampled_gpu_driver_peak_bytes=memory.driver_peak if device=="mps" else None,median_ms=float(np.median(samples)),p95_ms=float(np.percentile(samples,95)),
                std_ms=float(np.std(samples)),min_ms=float(min(samples)),repeats=repeats,
                throughput_s=units/(np.median(samples)/1000),cpu_ms=float(np.median(cpu)),
                sampled_process_tree_peak_rss_bytes=memory.peak,samples_ms=samples)


def device_timed(fn,device,repeats):
    if device=='cpu':return {}
    event_type=torch.cuda.Event if device=='cuda' else torch.mps.Event
    samples=[]
    try:
        for _ in range(repeats):
            start=event_type(enable_timing=True);end=event_type(enable_timing=True)
            start.record();fn();end.record();sync(device);end.synchronize()
            samples.append(start.elapsed_time(end))
    except RuntimeError as error:
        if device=='mps' and 'not recorded after' in str(error):
            return dict(device_event_unavailable=str(error))
        raise
    return dict(device_event_median_ms=float(np.median(samples)),device_event_p95_ms=float(np.percentile(samples,95)),device_event_samples_ms=samples)
