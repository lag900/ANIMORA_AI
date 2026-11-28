"""Phase 2 demo: two original characters x 4 views, one environment, three storyboard frames, offline-proof report.
Every image is produced by ImageGenerator. If generation fails, the demo reports failure; it never substitutes placeholders."""
from __future__ import annotations
import json, time
from pathlib import Path
from . import db, modelstore
from .characters import CharacterStudio
from .imagegen import ImageGenerator, GenParams, view_prompt, GenerationFailed
from .memory import ProductionMemory
from .netguard import NetworkGuard

CHARACTERS = {
    "Mimo": {"description": "Mimo, an original cartoon baby elephant with teal skin, big round ears, a small yellow scarf and red sneakers", "seed": 1101,
             "palette": ["#2aa7a0", "#f2c230", "#d93a3a"]},
    "Zizo": {"description": "Zizo, an original cartoon orange fox kid with a blue backpack, round glasses, white-tipped bushy tail", "seed": 2202,
             "palette": ["#f28a30", "#2f6fd6", "#ffffff"]},
}
ENVIRONMENT = {"name": "Courtyard", "description": "a sunny cartoon Alexandrian courtyard with a fountain, a mango tree, striped awnings and tiled floor, no characters", "seed": 3303}
FRAMES = [
    "Mimo and Zizo discover a glowing lantern near the fountain, wide shot, cartoon storyboard frame",
    "Mimo and Zizo look at each other in surprise, medium shot, cartoon storyboard frame",
    "Mimo and Zizo run together across the courtyard, dynamic low angle shot, cartoon storyboard frame",
]

def run_demo(out_dir: str, models_dir: str | None = None, model: str | None = None, steps: int = 25, size: int | None = None,
             auto_approve: bool = False, loader=None, blocker: bool = True) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = NetworkGuard(block=blocker); t0 = time.time()
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "assets": [], "failures": [], "reference_approval": "auto (--auto-approve)" if auto_approve else "pending human approval"}
    with guard:
        gen = ImageGenerator(models_dir, loader=loader)
        avail = gen.available_models() if loader is None else [model or "sd15"]
        model = model or ("sdxl" if "sdxl" in avail and (not gen.cuda or gen.gpu.budget >= 4800) else "sd15")
        if model not in avail:
            report.update(ok=False, error=f"model {model!r} not installed (installed: {avail}). Run: animora models download {model}")
            return _finish(report, guard, out, gen)
        if loader is None and not Path(modelstore.model_dir(gen.models_dir, "ip-adapter"), "ANIMORA_MANIFEST.json").exists():
            report.update(ok=False, error="ip-adapter not installed (needed for consistent views/frames). Run: animora models download ip-adapter")
            return _finish(report, guard, out, gen)
        size = size or (768 if model == "sdxl" else 512)
        con = db.connect(str(out / "demo.sqlite")); pid = db.create_project(con, "phase2-demo")
        studio = CharacterStudio(con, pid); mem = ProductionMemory(con, pid); ids = {}
        def make(key, params, path, **meta):
            try: m = gen.generate_with_fallback(params, str(path)); report["assets"].append({"id": key, "path": str(path), **meta, "seed": params.seed,
                  "model_used": m["model"]["key"], "validated_on_gpu": m["validated_on_gpu"], "generate_seconds": m["generate_seconds"], "resources": m["resources"]}); return m
            except GenerationFailed as e: report["failures"].append({"id": key, "error": str(e), "attempts": e.attempts}); return None
        fronts = {}
        for name, c in CHARACTERS.items():
            cid = studio.create(name, {"palette": c["palette"], "canonical_description": c["description"]}); ids[name] = cid
            mem.set_fact(f"character.{name}.description", c["description"], "human")
            m = make(f"{name}:front", GenParams(view_prompt(c["description"], "front"), width=size, height=size, steps=steps, seed=c["seed"], model=model), out / f"{name}_front.png", character=cid, view="front")
            if m: fronts[name] = str(out / f"{name}_front.png"); rid = studio.add_reference(cid, "front", fronts[name]); studio.approve_canonical(cid, [rid]) if auto_approve else None
        for name, c in CHARACTERS.items():
            if name not in fronts: continue
            for i, view in enumerate(("three_quarter", "side", "back")):
                m = make(f"{name}:{view}", GenParams(view_prompt(c["description"], view), width=size, height=size, steps=steps, seed=c["seed"] + 1 + i, model=model,
                         ip_images=[fronts[name]], ip_scale=0.6), out / f"{name}_{view}.png", character=ids[name], view=view, conditioned_on=fronts[name])
                if m and auto_approve: studio.add_reference(ids[name], view, str(out / f"{name}_{view}.png"))
        make("environment", GenParams(ENVIRONMENT["description"] + ", cartoon background, flat colors", width=size, height=size, steps=steps, seed=ENVIRONMENT["seed"], model=model), out / "environment.png", location=ENVIRONMENT["name"])
        refs = [fronts[n] for n in CHARACTERS if n in fronts]
        for i, desc in enumerate(FRAMES):
            m = make(f"frame{i+1}", GenParams(desc + ", " + ENVIRONMENT["description"], width=size, height=size, steps=steps, seed=4400 + i, model=model, ip_images=refs, ip_scale=0.5),
                     out / f"frame{i+1}.png", conditioned_on=refs)
            if m and auto_approve:
                for n, cid in ids.items():
                    if n in fronts: report["assets"][-1].setdefault("identity_eval", {})[n] = studio.evaluate(cid, str(out / f"frame{i+1}.png"), min_similarity=0.0)
        gen.unload()
    ok = not report["failures"] and len(report["assets"]) == 12
    report.update(ok=ok, model=model, device="cuda" if gen.cuda else "cpu")
    return _finish(report, guard, out, gen)

def _finish(report, guard, out, gen):
    report["network_audit"] = guard.report(); report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    report["label"] = ("GPU-tested by this run" if report.get("ok") and gen.cuda else "NOT GPU-validated" if not gen.cuda else "FAILED")
    report["limitations"] = ["identity metric is a colour/layout baseline, not a face-identity model", "IP-Adapter consistency is approximate: expect drift between views",
                             "multi-reference frames pass a list of images to a single IP-Adapter (unvalidated in diffusers on this setup)"]
    (out / "demo_report.json").write_text(json.dumps(report, indent=2)); return report
