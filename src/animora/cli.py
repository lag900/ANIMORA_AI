import argparse, json, sys
from . import hardware, planner, modelstore

def main(argv=None):
    p = argparse.ArgumentParser("animora")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hardware", help="detect hardware and print adaptive plan")
    m = sub.add_parser("models", help="plan/download/verify models"); ms = m.add_subparsers(dest="mcmd", required=True)
    for n in ("plan", "download", "status"):
        s = ms.add_parser(n); s.add_argument("keys", nargs="*", default=["sd15", "sdxl", "ip-adapter"]); s.add_argument("--models-dir", default=modelstore.default_models_dir())
        if n == "download": s.add_argument("--yes", action="store_true", help="skip the interactive confirmation (you still must name the models)")
    d = sub.add_parser("demo", help="Phase 2 demo: 2 characters, views, environment, 3 frames")
    d.add_argument("--out", default="outputs/demo"); d.add_argument("--models-dir", default=modelstore.default_models_dir())
    d.add_argument("--model", choices=["sdxl", "sd15"]); d.add_argument("--steps", type=int, default=25); d.add_argument("--auto-approve", action="store_true")
    g = sub.add_parser("gen", help="generate one image"); g.add_argument("prompt"); g.add_argument("--out", default="outputs/gen.png"); g.add_argument("--model", default="sd15")
    g.add_argument("--seed", type=int, default=0); g.add_argument("--models-dir", default=modelstore.default_models_dir())
    a = p.parse_args(argv)
    if a.cmd == "hardware":
        rep = hardware.detect(); out = rep.to_dict()
        out["plan"] = {k: (v.__dict__ if v else None) for k, v in planner.plan_placement(rep, ["llm", "image", "video", "tts", "stt"])["assignments"].items()}
        out["cpu_benchmark"] = planner.cpu_benchmark(); print(json.dumps(out, indent=2))
    elif a.cmd == "models":
        pl = modelstore.plan(a.keys, a.models_dir)
        gb = lambda b: round(b / 2**30, 2)
        if a.mcmd in ("plan", "status"):
            for it in pl["items"]: print(f"{it['key']:12} total {gb(it['total_bytes'])} GB, to download {gb(it['to_download_bytes'])} GB, installed={it['complete']}, licence={it['license']['license']} ({it['license']['commercial']}: {it['license']['note']})")
            print(f"download total {gb(pl['download_bytes'])} GB, free {gb(pl['free_bytes'])} GB, left after {pl['left_after_gb']} GB, 15 GB floor ok: {pl['fits_with_floor']}")
        else:
            if not pl["fits_with_floor"]: sys.exit("refusing: would leave less than the 15 GB disk floor")
            print(f"About to download {gb(pl['download_bytes'])} GB for: {', '.join(a.keys)}")
            if not a.yes and input("Type 'yes' to download: ").strip().lower() != "yes": sys.exit("aborted, nothing downloaded")
            for k in a.keys: print(json.dumps(modelstore.download(k, a.models_dir, consent=True)["licensing"]))
    elif a.cmd == "demo":
        from .demo import run_demo
        r = run_demo(a.out, a.models_dir, a.model, a.steps, auto_approve=a.auto_approve)
        print(json.dumps({k: r.get(k) for k in ("ok", "label", "model", "device", "error", "network_audit")}, indent=2)); sys.exit(0 if r.get("ok") else 1)
    elif a.cmd == "gen":
        from .imagegen import ImageGenerator, GenParams
        print(json.dumps(ImageGenerator(a.models_dir).generate_with_fallback(GenParams(a.prompt, model=a.model, seed=a.seed, width=512, height=512), a.out), indent=2)[:1500])
