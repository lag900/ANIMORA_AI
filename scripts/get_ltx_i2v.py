#!/usr/bin/env python3
"""Download LTX-Video 2B distilled (0.9.8) + T5-XXL text encoder for the local image-to-video test. RUN ON YOUR OWN MACHINE.
Shows size/licence/disk, asks consent, downloads pinned revisions, verifies sha256. Never run in the dev sandbox."""
import argparse, hashlib, shutil, sys, urllib.request
from pathlib import Path

LTX = ("Lightricks/LTX-Video", "8984fa25007f376c1a299016d0957a37a2f797bb")
T5 = ("city96/t5-v1_1-xxl-encoder-bf16", "1b9c856aadb864af93c1dcdc226c2774fa67bc86")
FILES = [  # (repo, rev), name, size, sha256 or None (small files: size only)
    (LTX, "ltxv-2b-0.9.8-distilled.safetensors", 6340744492, "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f"),
    (T5, "model.safetensors", 9524648592, "565cb2487351282e8e4dbeb88e63f4ad28217ce0439f5a8e6525a924807d2d9b"),
    (T5, "spiece.model", 791656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    (T5, "config.json", 795, None), (T5, "tokenizer_config.json", 1857, None), (T5, "special_tokens_map.json", 1786, None),
]
DISK_FLOOR_GB = 15
LICENCE = ("LTX-Video 0.9.8 weights: 'LTX-Video Open Weights License' (Lightricks). I read the text: royalty-free grant to use, modify, distribute; no revenue "
           "threshold found in it; binding use-based restrictions (Attachment A, e.g. no harming minors, no false information, no illegal use) must be passed on if "
           "you redistribute. Read it yourself before commercial release: huggingface.co/Lightricks/LTX-Video (LTX-Video-Open-Weights-License-0.X.txt). "
           "The newer LTX-2.x line has a different licence (free under 10M USD revenue) and is NOT what this downloads. "
           "T5-XXL encoder: google T5 v1.1 is Apache-2.0; this is a community bf16 conversion (city96) whose own licence field is empty, so the mirror's terms are unverified.")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dest", default="models/ltx_i2v"); ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(); dest = Path(a.dest).expanduser(); dest.mkdir(parents=True, exist_ok=True)
    total = sum(f[2] for f in FILES); need = [f for f in FILES if not (dest / f[1]).exists() or (dest / f[1]).stat().st_size != f[2]]
    todo = sum(f[2] for f in need); free = shutil.disk_usage(dest).free
    print(f"Files: {len(FILES)}, total {total/1e9:.2f} GB, still to download {todo/1e9:.2f} GB\nFree disk: {free/1e9:.1f} GB (floor {DISK_FLOOR_GB} GB)\nLicence: {LICENCE}")
    if free - todo < DISK_FLOOR_GB * 1e9: sys.exit(f"Refusing: would leave less than {DISK_FLOOR_GB} GB free.")
    if not a.yes and input("Download now? type 'yes' to consent: ").strip().lower() != "yes": sys.exit("Cancelled, nothing downloaded.")
    for (repo, rev), name, size, want in FILES:
        out = dest / name
        if not (out.exists() and out.stat().st_size == size):
            print("downloading", name, f"{size/1e6:.1f} MB")
            urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/{rev}/{name}", str(out) + ".part"); Path(str(out) + ".part").rename(out)
        got = sha256(out)
        if out.stat().st_size != size or (want and got != want): out.unlink(); sys.exit(f"CHECK FAILED for {name}; deleted. got {got}")
        print("ok", name, got[:16], "" if want else "(size matched)")
    print("Done. Next: python scripts/run_i2v_ltx.py --image <frame or folder> --prompt '...'")

if __name__ == "__main__": main()
