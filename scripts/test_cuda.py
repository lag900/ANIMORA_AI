#!/usr/bin/env python3
"""Validate NVIDIA driver <-> PyTorch CUDA compatibility and run a real kernel + OOM-recovery check."""
import sys; sys.path.insert(0, "scripts")
from _common import finish, sh
rc, smi, _ = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
if rc: finish("test_cuda", "Unavailable", {"error": "nvidia-smi not found or failed: no usable NVIDIA driver"})
try: import torch
except ImportError: finish("test_cuda", "Unavailable", {"error": "torch not installed", "nvidia_smi": smi.strip()})
if not torch.cuda.is_available():
    finish("test_cuda", "Failed", {"error": "torch.cuda.is_available() is False (driver/torch CUDA mismatch?)", "torch": torch.__version__, "torch_cuda": torch.version.cuda, "nvidia_smi": smi.strip()})
import time
n = 4096; a = torch.randn(n, n, device="cuda", dtype=torch.float16); torch.cuda.synchronize(); a @ a; torch.cuda.synchronize()
t = time.perf_counter(); [a @ a for _ in range(10)]; torch.cuda.synchronize(); tf = 10 * 2 * n**3 / (time.perf_counter() - t) / 1e12
total = torch.cuda.mem_get_info()[1]
try: torch.empty(total * 2, dtype=torch.uint8, device="cuda"); oom = "no OOM raised"
except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); oom = "caught and recovered"
finish("test_cuda", "GPU Validated", {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "nvidia_smi": smi.strip(),
        "fp16_matmul_tflops": round(tf, 2), "oom_recovery": oom, "bf16_supported": torch.cuda.is_bf16_supported()})
