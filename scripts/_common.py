import json, sys, time, pathlib, subprocess
LABELS = ("Implemented", "CPU Validated", "GPU Validated", "Hardware Limited", "Experimental", "Failed")
def finish(name, status, data, code=None):
    """status in LABELS or 'Unavailable' (prerequisite missing: nothing measured). Writes reports/<name>.json."""
    out = {"script": name, "status": status, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **data}
    d = pathlib.Path(__file__).resolve().parent.parent / "reports"; d.mkdir(exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    sys.exit(code if code is not None else (0 if status not in ("Failed", "Unavailable") else 2))
def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout); return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, "", str(e)
def gpu_sampler():
    """Returns a function giving (vram_used_mb, temp_c) from nvidia-smi, or None."""
    def f():
        rc, o, _ = sh(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"])
        if rc: return None
        a, b = o.strip().splitlines()[0].split(","); return int(a), int(b)
    return f if f() else None
