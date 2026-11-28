"""Run the Blender scene builder headless (Cycles CPU works; Eevee needs GL/GPU)."""
from __future__ import annotations
import json, os, shutil, subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "blender" / "scene_build.py"

def find_blender() -> str | None:
    return os.environ.get("ANIMORA_BLENDER") or shutil.which("blender")

def render(spec: dict, work: str, timeout: int = 1800) -> dict:
    b = find_blender()
    if not b: raise RuntimeError("blender not found (set ANIMORA_BLENDER)")
    Path(work).mkdir(parents=True, exist_ok=True)
    spec = {**spec, "out_dir": str(Path(work) / "out")}
    sp = Path(work) / "spec.json"; sp.write_text(json.dumps(spec))
    r = subprocess.run([b, "-b", "-P", str(SCRIPT), "--", str(sp)], capture_output=True, text=True, timeout=timeout)
    rp = Path(spec["out_dir"]) / "result.json"
    if not rp.exists(): raise RuntimeError("blender produced no result.json: " + r.stdout[-500:] + r.stderr[-500:])
    res = json.loads(rp.read_text())
    if res.get("errors"): raise RuntimeError("blender errors: " + "; ".join(res["errors"])[:800])
    return res
