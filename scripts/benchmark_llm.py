#!/usr/bin/env python3
"""Benchmark a running local llama.cpp server (llama-server -m Qwen3-4B-Q4_K_M.gguf -ngl 99 -c 4096). Usage: benchmark_llm.py [base_url]"""
import sys, time, json, urllib.request; sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from _common import finish, gpu_sampler
from animora.llm import assert_local
url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
assert_local(url); s = gpu_sampler(); peak = 0
req = urllib.request.Request(url + "/v1/chat/completions", json.dumps({"model": "local", "max_tokens": 200, "messages": [{"role": "user", "content": "Write a 120-word story about a cat in Alexandria."}]}).encode(), {"Content-Type": "application/json"})
try:
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r: d = json.loads(r.read())
    dt = time.perf_counter() - t
except OSError as e:
    finish("benchmark_llm", "Unavailable", {"error": f"no llama.cpp server at {url}: {e}"})
toks = d["usage"]["completion_tokens"]; vr = s() if s else None
finish("benchmark_llm", "GPU Validated" if s else "CPU Validated", {"tokens": toks, "seconds": round(dt, 2), "tokens_per_s": round(toks / dt, 2), "vram_used_mb_after": vr[0] if vr else None, "gpu_temp_c": vr[1] if vr else None, "note": "status reflects whether nvidia-smi was present, not whether the server offloaded layers (-ngl); check server log"})
