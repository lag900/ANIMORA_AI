"""Commercial-use licence classification for model weights. Informational, NOT legal advice."""
from __future__ import annotations
import json
from pathlib import Path

POLICY = {
    "apache-2.0": ("yes", "permissive"),
    "mit": ("yes", "permissive"),
    "openrail++": ("restricted", "commercial use allowed, with use-based restrictions that must be passed on (CreativeML OpenRAIL++-M)"),
    "creativeml-openrail-m": ("restricted", "commercial use allowed, with use-based restrictions that must be passed on (CreativeML OpenRAIL-M)"),
    "cc-by-nc-4.0": ("no", "non-commercial only"),
    "flux-1-dev-non-commercial-license": ("no", "non-commercial only"),
}

class LicenseBlocked(Exception): pass

def classify(license_id: str | None) -> dict:
    lid = (license_id or "").lower()
    status, note = POLICY.get(lid, ("unknown", "licence not recognised: review manually before commercial use"))
    return {"license": license_id, "commercial": status, "note": note}

def assert_commercial_ok(license_id: str | None, allow_restricted: bool = True) -> dict:
    c = classify(license_id)
    if c["commercial"] in ("no", "unknown") or (c["commercial"] == "restricted" and not allow_restricted):
        raise LicenseBlocked(f"{license_id}: {c['note']}")
    return c

def write_manifest(model_dir: str, info: dict) -> None:
    Path(model_dir, "ANIMORA_MANIFEST.json").write_text(json.dumps(info, indent=2))

def read_manifest(model_dir: str) -> dict | None:
    p = Path(model_dir, "ANIMORA_MANIFEST.json")
    return json.loads(p.read_text()) if p.exists() else None
