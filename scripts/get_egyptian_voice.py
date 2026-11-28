#!/usr/bin/env python3
"""Download the NAMAA Egyptian Chatterbox voice for local testing. RUN ON YOUR OWN MACHINE.
Shows size, licence note and disk check, asks consent, downloads pinned revisions, verifies sha256.
Not run in the dev sandbox (never downloaded there). Recipe follows the model card: base Chatterbox files + NAMAA t3 weights."""
import argparse, hashlib, shutil, sys, urllib.request
from pathlib import Path

NAMAA = ("NAMAA-Space/NAMAA-Egyptian-TTS", "bee585b6bc3a3180e257f57d5fd84fa14c31db83")
BASE = ("ResembleAI/chatterbox", "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18")
FILES = [  # repo, filename, size, sha256 (None for small json: size checked, hash printed)
    (NAMAA, "t3_mtl23ls_v2.safetensors", 2143989752, "091507e8c2b2918061879f5477f5b43b15d13a7569ac38edc32def959fedc567"),
    (BASE, "s3gen.pt", 1057165844, "9b9ff07e60b20c136e2b1b3d7563a24604e8d2c4c267888d1ee929dd0151d2a3"),
    (BASE, "ve.pt", 5698626, "4b16d836bc598509860f6fa068165a8bb5e9ac84f05582dfcf278a5a372879f1"),
    (BASE, "conds.pt", 107374, "6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e"),
    (BASE, "grapheme_mtl_merged_expanded_v1.json", 69989, None),
    (BASE, "Cangjie5_TC.json", 1920163, None),
]
DISK_FLOOR_GB = 15
LICENCE = ("NAMAA card: MIT. Base Chatterbox: MIT (repo archived, no support). Training-data provenance of the Egyptian fine-tune is NOT stated "
           "by the authors: ask them before any commercial release. Chatterbox outputs carry an inaudible PerTh watermark.")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dest", default="models/egyptian_chatterbox"); ap.add_argument("--yes", action="store_true", help="skip the prompt (still checks disk)")
    a = ap.parse_args(); dest = Path(a.dest).expanduser(); dest.mkdir(parents=True, exist_ok=True)
    total = sum(f[2] for f in FILES); need = [f for f in FILES if not (dest / f[1]).exists() or (dest / f[1]).stat().st_size != f[2]]
    todo = sum(f[2] for f in need); free = shutil.disk_usage(dest).free
    print(f"Files: {len(FILES)}, total {total/1e9:.2f} GB, still to download {todo/1e9:.2f} GB\nFree disk: {free/1e9:.1f} GB (floor {DISK_FLOOR_GB} GB)\nLicence: {LICENCE}")
    if free - todo < DISK_FLOOR_GB * 1e9: sys.exit(f"Refusing: would leave less than {DISK_FLOOR_GB} GB free.")
    if not a.yes and input("Download now? type 'yes' to consent: ").strip().lower() != "yes": sys.exit("Cancelled, nothing downloaded.")
    for (repo, rev), name, size, want in FILES:
        out = dest / name
        if not (out.exists() and out.stat().st_size == size):
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"; print("downloading", name, f"{size/1e6:.1f} MB")
            urllib.request.urlretrieve(url, str(out) + ".part"); Path(str(out) + ".part").rename(out)
        got = sha256(out)
        if out.stat().st_size != size or (want and got != want): out.unlink(); sys.exit(f"CHECK FAILED for {name}; deleted. got {got}")
        print("ok", name, got[:16], "" if want else "(no pinned hash; size matched)")
    print("Done. Next: python scripts/test_egyptian_voices.py --model-dir", dest)

if __name__ == "__main__": main()
