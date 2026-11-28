"""Hardware Intelligence: model/quantization selection, safe video settings, multi-GPU placement,
alternatives when hardware is limiting, and real CPU benchmarking. No GPU model is hardcoded."""
from __future__ import annotations
import json, time
from dataclasses import dataclass
from importlib import resources
import numpy as np
from .hardware import HardwareReport

QUANT_ORDER = ["fp16", "fp8", "q8_0", "int8", "q4", "q4_k_m"]  # best quality first
SAFETY = 0.85  # never plan above 85% of free VRAM
RES_LADDER = [(1920, 1080), (1280, 720), (1024, 576), (854, 480), (640, 360), (512, 320), (512, 288)]

def load_catalog(path: str | None = None) -> list[dict]:
    if path:
        return json.load(open(path))["models"]
    return json.loads(resources.files("animora").joinpath("model_catalog.json").read_text())["models"]

@dataclass
class Choice:
    model_id: str
    quant: str
    vram_mb: int
    gpu_index: int | None  # None = CPU
    quality: int

def _quant_rank(q): return QUANT_ORDER.index(q) if q in QUANT_ORDER else len(QUANT_ORDER)

def select_model(kind: str, free_vram_mb: int, catalog: list[dict] | None = None, allow_cpu: bool = True,
                 headroom: float = 0.25) -> Choice | None:
    """Highest-quality model that fits SAFETY*free VRAM. Per model, prefers the best quantization that still leaves
    `headroom` of the budget free for KV cache/activations; otherwise the best that merely fits. CPU-capable quants are the fallback."""
    cat = catalog or load_catalog()
    budget = free_vram_mb * SAFETY
    best = None
    for m in (x for x in cat if x["kind"] == kind):
        quants = sorted(m["vram_mb"].items(), key=lambda kv: _quant_rank(kv[0]))
        gpu_q = [(q, v) for q, v in quants if q != "cpu" and v <= budget]
        roomy = [(q, v) for q, v in gpu_q if v <= budget * (1 - headroom)]
        pick = (roomy or gpu_q or [(q, v) for q, v in quants if q == "cpu" and allow_cpu] or [None])[0]
        if pick is None: continue
        key = (m["quality"], 1 if pick in roomy else 0, -pick[1])
        if best is None or key > best[0]:
            best = (key, Choice(m["id"], pick[0], pick[1], None, m["quality"]))
    return best[1] if best else None

def video_vram_mb(model: dict, quant: str, width: int, height: int, frames: int) -> float:
    return model["vram_mb"][quant] + model["per_mpx_frame_mb"] * (width * height / 1e6) * frames

def safe_video_settings(free_vram_mb: int, model_id: str, fps: int = 16, want_seconds: float = 5.0,
                        catalog: list[dict] | None = None, calibration: dict | None = None) -> dict | None:
    """Largest resolution (then longest clip, up to want_seconds) whose *estimated* VRAM fits SAFETY*free.
    `calibration` may carry measured {'mb_per_mpx_frame': x} from scripts/validate_gpu.py to replace the estimate."""
    cat = catalog or load_catalog()
    m = next((x for x in cat if x["id"] == model_id), None)
    if m is None or m["kind"] != "video": raise KeyError(model_id)
    if calibration and "mb_per_mpx_frame" in calibration:
        m = {**m, "per_mpx_frame_mb": calibration["mb_per_mpx_frame"]}
    budget = free_vram_mb * SAFETY
    for q, _ in sorted(m["vram_mb"].items(), key=lambda kv: _quant_rank(kv[0])):
        for (w, h) in RES_LADDER:
            max_frames = int((budget - m["vram_mb"][q]) / (m["per_mpx_frame_mb"] * w * h / 1e6)) if budget > m["vram_mb"][q] else 0
            frames = min(max_frames, int(want_seconds * fps))
            if frames >= 16:  # clips shorter than 16 frames are not useful
                chunks = max(1, -(-int(want_seconds * fps) // frames))
                return {"model": model_id, "quant": q, "width": w, "height": h, "frames_per_chunk": frames,
                        "fps": fps, "chunks_for_requested_duration": chunks, "batch_size": 1,
                        "estimated_vram_mb": video_vram_mb(m, q, w, h, frames),
                        "estimate": calibration is None}
    return None

def plan_placement(report: HardwareReport, kinds: list[str], catalog: list[dict] | None = None) -> dict:
    """Assign one model per kind to GPUs (multi-GPU aware, greedy by free VRAM). Models that do not
    share a GPU are loaded sequentially by GPUResourceManager at run time."""
    cat = catalog or load_catalog()
    free = {i: g.vram_free_mb for i, g in enumerate(report.gpus)}
    plan, notes = {}, []
    for kind in kinds:
        best_gpu = max(free, key=free.get) if free else None
        ch = select_model(kind, free[best_gpu] if best_gpu is not None else 0, cat)
        if ch is None:
            notes.append(f"{kind}: no model fits"); plan[kind] = None; continue
        ch.gpu_index = best_gpu if ch.vram_mb > 0 else None
        plan[kind] = ch
    return {"assignments": plan, "notes": notes, "gpus": len(report.gpus)}

def recommend_alternatives(report: HardwareReport, wanted_model_id: str, catalog: list[dict] | None = None) -> dict:
    """If a wanted model does not fit, say why and what fits instead / what upgrade would unlock it."""
    cat = catalog or load_catalog()
    m = next(x for x in cat if x["id"] == wanted_model_id)
    free = max((g.vram_free_mb for g in report.gpus), default=0)
    need = min(v for q, v in m["vram_mb"].items() if q != "cpu") if any(q != "cpu" for q in m["vram_mb"]) else 0
    if need <= free * SAFETY:
        return {"fits": True, "model": wanted_model_id}
    alt = select_model(m["kind"], free, cat)
    return {"fits": False, "model": wanted_model_id, "needs_vram_mb_min": need, "free_vram_mb": free,
            "alternative": alt.__dict__ if alt else None,
            "fallback": None if alt else "no generative model of this kind fits; use the Blender animation pipeline",
            "upgrade_hint": f"~{int(need / SAFETY)} MB free VRAM needed at the smallest quantization"}

def cpu_benchmark(n: int = 512, repeats: int = 3) -> dict:
    """Real measured float32 matmul throughput on this CPU."""
    a = np.random.rand(n, n).astype(np.float32); b = np.random.rand(n, n).astype(np.float32)
    a @ b
    t = time.perf_counter()
    for _ in range(repeats): a @ b
    dt = (time.perf_counter() - t) / repeats
    return {"device": "cpu", "matmul_n": n, "seconds": dt, "gflops": 2 * n ** 3 / dt / 1e9}
