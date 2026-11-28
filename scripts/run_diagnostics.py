#!/usr/bin/env python3
"""Runs every check as a subprocess, captures return code/stdout tail/stderr/exceptions, merges per-script JSON into reports/diagnostics.json."""
import json, os, pathlib, platform, shutil, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parent.parent; os.chdir(ROOT); (ROOT / "reports").mkdir(exist_ok=True)
PY = sys.executable
def step(name, cmd, report=None, timeout=1800):
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout); rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e: rc, out, err = 124, "", f"timeout after {timeout}s"
    except OSError as e: rc, out, err = 127, "", str(e)
    d = {"name": name, "cmd": " ".join(cmd), "returncode": rc, "seconds": round(time.time() - t, 1), "stdout_tail": out[-1500:], "stderr_tail": err[-1500:]}
    if report and (ROOT / "reports" / report).exists():
        try: d["report"] = json.loads((ROOT / "reports" / report).read_text())
        except ValueError: d["report_error"] = "unparseable"
    st = d.get("report", {}).get("status")
    d["status"] = st if st else ("Passed (exit 0)" if rc == 0 else "Failed")
    return d
steps = [step("cpu_tests", [PY, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider"], timeout=900),
         step("hardware", [PY, "scripts/check_hardware.py"], "check_hardware.json"),
         step("cuda", [PY, "scripts/test_cuda.py"], "test_cuda.json")]
steps.append(step("blender", [PY, "scripts/benchmark_blender.py"], "benchmark_blender.json") if shutil.which("blender") else
             {"name": "blender", "status": "Skipped (blender not installed)"})
steps.append(step("image_generation", [PY, "scripts/benchmark_image.py"], "benchmark_image.json"))
steps.append(step("offline_pipeline", [PY, "scripts/test_offline_pipeline.py"], "test_offline_pipeline.json"))
gpu_ok = any(s.get("report", {}).get("status") == "GPU Validated" for s in steps if s["name"] in ("cuda", "image_generation"))
out = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.node(), "python": sys.version.split()[0], "steps": steps,
       "summary": {s["name"]: s["status"] for s in steps},
       "failures": [{"step": s["name"], "stderr_tail": s.get("stderr_tail"), "stdout_tail": s.get("stdout_tail", "")[-500:]} for s in steps if s.get("status") in ("Failed", "Unavailable", "Hardware Limited")],
       "gpu_generation_validated": gpu_ok}
(ROOT / "reports" / "diagnostics.json").write_text(json.dumps(out, indent=2))
print(json.dumps({"summary": out["summary"], "gpu_generation_validated": gpu_ok, "report": "reports/diagnostics.json"}, indent=2))
sys.exit(0 if gpu_ok else 1)
