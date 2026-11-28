#!/usr/bin/env python3
"""Real image-generation benchmark with the installed model (SDXL if installed and it fits, else SD1.5). Reports measured time/VRAM/RAM/temp.
Never marks GPU Validated without CUDA and a written image."""
import sys, time, json; sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from _common import finish
try: import torch
except ImportError: finish("benchmark_image", "Unavailable", {"error": "torch not installed (run ./setup.sh)"})
from animora.imagegen import ImageGenerator, GenParams, GenerationFailed
g = ImageGenerator(); avail = g.available_models()
if not avail: finish("benchmark_image", "Unavailable", {"error": "no verified model installed. Run: .venv/bin/animora models download sd15", "device": "cuda" if g.cuda else "cpu"})
if not g.cuda: finish("benchmark_image", "Unavailable", {"error": "no CUDA device: refusing to benchmark on CPU", "installed": avail})
model = sys.argv[1] if len(sys.argv) > 1 else ("sdxl" if "sdxl" in avail else "sd15"); size = 768 if model == "sdxl" else 512
runs = []
try:
    for i in range(2):  # run 1 includes model load, run 2 is steady state
        m = g.generate(GenParams("a friendly original cartoon robot, flat colors, white background", model=model, width=size, height=size, steps=20, seed=5 + i), f"reports/bench_{model}_{i}.png")
        runs.append({"load_seconds": m["load_seconds"], "generate_seconds": m["generate_seconds"], "resources": m["resources"], "offload": m["offload"], "attempts": m["attempts"]})
except GenerationFailed as e:
    finish("benchmark_image", "Hardware Limited" if any(a.get("oom") for a in e.attempts) else "Failed", {"model": model, "error": str(e), "attempts": e.attempts})
finish("benchmark_image", "GPU Validated", {"model": model, "size": size, "steps": 20, "runs": runs, "images": [f"reports/bench_{model}_{i}.png" for i in range(2)], "versions": m["versions"]})
