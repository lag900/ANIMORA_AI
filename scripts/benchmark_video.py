#!/usr/bin/env python3
"""Experimental: LTX-Video 2B via diffusers at 512x320, ~2 s. Needs local model dir (never auto-downloaded). Usage: benchmark_video.py MODEL_DIR"""
import sys, time; sys.path.insert(0, "scripts")
from _common import finish
try: import torch, diffusers
except ImportError as e: finish("benchmark_video", "Unavailable", {"error": f"missing dependency: {e}"})
if not torch.cuda.is_available(): finish("benchmark_video", "Unavailable", {"error": "no CUDA device; not measuring on CPU"})
if len(sys.argv) < 2: finish("benchmark_video", "Unavailable", {"error": "pass a local LTX model directory"})
torch.cuda.reset_peak_memory_stats()
try:
    p = diffusers.LTXPipeline.from_pretrained(sys.argv[1], torch_dtype=torch.bfloat16, local_files_only=True)
    p.enable_model_cpu_offload(); p.vae.enable_tiling()
    t = time.perf_counter(); out = p(prompt="a cartoon cat walks across a room", width=512, height=320, num_frames=49, num_inference_steps=30)
    dt = time.perf_counter() - t
    diffusers.utils.export_to_video(out.frames[0], "reports/bench_ltx.mp4", fps=24)
except torch.cuda.OutOfMemoryError:
    finish("benchmark_video", "Hardware Limited", {"error": "CUDA OOM at 512x320x49; use the Blender pipeline", "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20})
finish("benchmark_video", "Experimental", {"model": "ltx-video-2b", "resolution": "512x320", "frames": 49, "seconds": round(dt, 1), "peak_vram_mb": torch.cuda.max_memory_allocated() // 2**20, "output": "reports/bench_ltx.mp4"})
