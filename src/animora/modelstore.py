"""Model store: plan sizes, detect existing installs, enforce disk floor, consented resumable download, integrity manifest."""
from __future__ import annotations
import fnmatch, json, os, shutil
from importlib import resources
from pathlib import Path
from . import licensing
from .storage import DISK_FLOOR_GB, DiskFloorViolation, ConsentRequired, sha256_file, IntegrityError

def load_registry() -> dict:
    return json.loads(resources.files("animora").joinpath("models_registry.json").read_text())["models"]

def default_models_dir() -> str:
    return os.environ.get("ANIMORA_MODELS_DIR", str(Path.home() / "animora-data" / "models"))

def fetch_listing(repo: str, revision: str) -> list[dict]:
    """Live file listing (name, size, sha256) from the HuggingFace API. Needs network; used only by plan/download."""
    import urllib.request
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=30) as r:
        d = json.load(r)
    return [{"name": s["rfilename"], "size": s.get("size", 0), "sha256": (s.get("lfs") or {}).get("sha256")} for s in d["siblings"]]

def select_files(listing: list[dict], patterns: list[str]) -> list[dict]:
    return [f for f in listing if any(fnmatch.fnmatch(f["name"], p) for p in patterns)]

def model_dir(models_dir: str, key: str) -> str: return str(Path(models_dir) / key)

def installed_state(models_dir: str, key: str, files: list[dict]) -> dict:
    """Per-file presence+size check against the expected listing (detects partial installs)."""
    d = Path(model_dir(models_dir, key)); have, missing = 0, []
    for f in files:
        p = d / f["name"]
        if p.exists() and p.stat().st_size == f["size"]: have += f["size"]
        else: missing.append(f)
    return {"complete": not missing, "bytes_present": have, "missing": missing}

def find_existing_hf_cache(repo: str) -> str | None:
    """Detect an existing Hugging Face cache copy (avoids re-download if the user already has it)."""
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / ("models--" + repo.replace("/", "--"))
    return str(root) if root.exists() else None

def plan(keys: list[str], models_dir: str, listings: dict | None = None, floor_gb: float = DISK_FLOOR_GB) -> dict:
    """Storage calculation. `listings` may be injected (tests/offline); otherwise fetched live."""
    reg = load_registry(); items, need = [], 0
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    for k in keys:
        m = reg[k]; lst = (listings or {}).get(k) or fetch_listing(m["repo"], m["revision"])
        files = select_files(lst, m["allow_patterns"]); st = installed_state(models_dir, k, files)
        todo = sum(f["size"] for f in st["missing"])
        items.append({"key": k, "repo": m["repo"], "license": licensing.classify(m["license"]), "total_bytes": sum(f["size"] for f in files),
                      "to_download_bytes": todo, "complete": st["complete"], "existing_hf_cache": find_existing_hf_cache(m["repo"])})
        need += todo
    free = shutil.disk_usage(models_dir).free
    return {"items": items, "download_bytes": need, "free_bytes": free, "floor_gb": floor_gb,
            "fits_with_floor": free - need >= floor_gb * 2**30, "left_after_gb": round((free - need) / 2**30, 1)}

def _check_floor(models_dir, need, floor_gb):
    free = shutil.disk_usage(models_dir).free
    if free - need < floor_gb * 2**30:
        raise DiskFloorViolation(f"download of {need/2**30:.2f} GB would leave {(free-need)/2**30:.1f} GB, below the {floor_gb} GB floor")

def download(key: str, models_dir: str, consent: bool, listing: list[dict] | None = None, floor_gb: float = DISK_FLOOR_GB) -> dict:
    """Consent-gated, resumable (huggingface_hub resumes partial files), verified against API sha256, writes licence manifest."""
    if not consent: raise ConsentRequired(f"downloading {key} needs explicit consent")
    reg = load_registry()[key]; lst = listing or fetch_listing(reg["repo"], reg["revision"])
    files = select_files(lst, reg["allow_patterns"]); st = installed_state(models_dir, key, files)
    _check_floor(models_dir, sum(f["size"] for f in st["missing"]), floor_gb)
    if st["missing"]:
        from huggingface_hub import snapshot_download
        snapshot_download(reg["repo"], revision=reg["revision"], allow_patterns=reg["allow_patterns"], local_dir=model_dir(models_dir, key))
    return verify(key, models_dir, files)

def verify(key: str, models_dir: str, files: list[dict]) -> dict:
    d = Path(model_dir(models_dir, key)); bad = []
    for f in files:
        p = d / f["name"]
        if not p.exists() or p.stat().st_size != f["size"] or (f["sha256"] and sha256_file(str(p)) != f["sha256"]): bad.append(f["name"])
    if bad: raise IntegrityError(f"{key}: failed integrity check: {bad}")
    reg = load_registry()[key]
    info = {"key": key, "repo": reg["repo"], "revision": reg["revision"], "license": reg["license"], "licensing": licensing.classify(reg["license"]),
            "files": files, "verified": True}
    licensing.write_manifest(str(d), info); return info
