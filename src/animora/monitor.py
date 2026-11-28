"""Resource monitor: peak process RSS, peak CUDA memory, GPU temperature and VRAM via nvidia-smi sampling."""
from __future__ import annotations
import subprocess, threading, time
import psutil

def _smi():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if r.returncode: return None
        u, t, c = [int(float(x)) for x in r.stdout.strip().splitlines()[0].split(",")]
        return u, t, c
    except (OSError, subprocess.TimeoutExpired, ValueError): return None

class ResourceMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval, self.p = interval, psutil.Process()
        self.peak_rss_mb = 0.0; self.peak_vram_used_mb = None; self.peak_temp_c = None; self.samples = 0
    def _sample(self):
        self.peak_rss_mb = max(self.peak_rss_mb, self.p.memory_info().rss / 2**20)
        s = _smi()
        if s:
            self.peak_vram_used_mb = max(self.peak_vram_used_mb or 0, s[0]); self.peak_temp_c = max(self.peak_temp_c or 0, s[2])
        self.samples += 1
    def __enter__(self):
        self._stop = threading.Event(); self.t0 = time.perf_counter()
        try:
            import torch
            self._cuda = torch.cuda.is_available()
            if self._cuda: torch.cuda.reset_peak_memory_stats()
        except ImportError: self._cuda = False
        def loop():
            while not self._stop.is_set(): self._sample(); self._stop.wait(self.interval)
        self._th = threading.Thread(target=loop, daemon=True); self._th.start(); return self
    def __exit__(self, *e):
        self._stop.set(); self._th.join(); self._sample(); self.seconds = time.perf_counter() - self.t0
    def result(self) -> dict:
        r = {"seconds": round(self.seconds, 3), "peak_rss_mb": round(self.peak_rss_mb, 1), "peak_vram_used_mb_smi": self.peak_vram_used_mb,
             "peak_gpu_temp_c": self.peak_temp_c, "cuda_peak_allocated_mb": None, "samples": self.samples}
        if self._cuda:
            import torch; r["cuda_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        return r
