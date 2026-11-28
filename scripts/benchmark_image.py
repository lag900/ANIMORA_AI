#!/usr/bin/env python3
"""Benchmark SDXL (low-mem) or SD1.5 with diffusers. Needs torch+diffusers and an already-downloaded local model dir. Usage: benchmark_image.py MODEL_DIR [sdxl|sd15]"""
import sys, time; sys.path.insert(0, "scripts")
from _common import finish
try: import torch, diffusers
except ImportError as e: finish("benchmark_image", "Unavailable", {"error": f"missing dependency: {e}"})
if not torch.cuda.is_available(): finish("benchmark_image", "Unavailable", {"error": "no CUDA device; not measuring on CPU"})
if len(sys.argv) < 2: finish("benchmark_image", "Unavailable", {"error": "pass a local model directory (no auto-download)"})
kind = sys.argv[2] if len(sys.argv) > 2 else "sdxl"
Pipe = diffusers.StableDiffusionXLPipeline if kind == "sdxl" else diffusers.StableDiffusionPipeline
torch.cuda.reset_peak_memory_stats()
try:
    p = Pipe.from_pretrained(sys.argv[1], torch_dtype=torch.float16, local_files_only=True)
    p.enable_model_cpu_offload(); p.enable_vae_tiling(); p.enable_attention_slicing()
    size = 768 if kind == "sdxl" else 512
    t = time.perf_counter(); img = p("a friendly cartoon robot, flat colors", num_inference_steps=20, width=size, height=size).images[0]
    dt = time.perf_counter() - t; img.save(f"reports/bench_{kind}.png")
except torch.cuda.OutOfMemoryError as e:
    finish("benchmark_image", "Hardware Limited", {"error": "CUDA OOM", "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20})
finish("benchmark_image", "GPU Validated", {"model": kind, "size": size, "steps": 20, "seconds": round(dt, 2), "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20})
