#!/usr/bin/env python3
"""Render a test scene in Blender: Eevee preview and Cycles (OptiX if available). Measured times only."""
import sys, time, tempfile, os; sys.path.insert(0, "scripts")
from _common import finish, sh
rc, v, _ = sh(["blender", "--version"])
if rc: finish("benchmark_blender", "Unavailable", {"error": "blender not on PATH"})
script = '''
import bpy, sys
engine = sys.argv[-2]; out = sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=False)
s = bpy.context.scene; s.render.engine = engine
s.render.resolution_x, s.render.resolution_y = 960, 540; s.render.filepath = out
if engine == "CYCLES":
    s.cycles.samples = 64
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = t; prefs.get_devices(); 
            if any(d.type == t for d in prefs.devices):
                for d in prefs.devices: d.use = d.type == t
                s.cycles.device = "GPU"; print("DEVICE", t); break
        except Exception: pass
bpy.ops.render.render(write_still=True)
'''
d = tempfile.mkdtemp(); sp = os.path.join(d, "r.py"); open(sp, "w").write(script)
res = {}
for eng in ("BLENDER_EEVEE_NEXT", "CYCLES"):
    t = time.perf_counter(); rc, o, e = sh(["blender", "-b", "-P", sp, "--", eng, os.path.join(d, eng + ".png")], 900)
    res[eng] = {"ok": rc == 0 and os.path.exists(os.path.join(d, eng + ".png")), "seconds": round(time.perf_counter() - t, 1),
                "device": next((l.split()[1] for l in o.splitlines() if l.startswith("DEVICE")), "cpu"), "err": e[-200:] if rc else ""}
gpu = any(r["device"] in ("OPTIX", "CUDA") for r in res.values())
finish("benchmark_blender", "GPU Validated" if gpu and all(r["ok"] for r in res.values()) else ("CPU Validated" if all(r["ok"] for r in res.values()) else "Failed"), {"blender": v.splitlines()[0], "renders": res})
