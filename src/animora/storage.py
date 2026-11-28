"""Storage budget, disk-floor enforcement, resumable verified downloads. Never auto-downloads: callers must pass explicit consent."""
from __future__ import annotations
import hashlib, os, shutil, urllib.request
from pathlib import Path

DISK_FLOOR_GB = 15.0

class DiskFloorViolation(Exception): pass
class IntegrityError(Exception): pass
class ConsentRequired(Exception): pass

def check_disk_floor(path: str, needed_bytes: int, floor_gb: float = DISK_FLOOR_GB) -> None:
    free = shutil.disk_usage(path).free
    if free - needed_bytes < floor_gb * 2**30:
        raise DiskFloorViolation(f"{needed_bytes/2**30:.2f} GB would leave {(free-needed_bytes)/2**30:.1f} GB free, below the {floor_gb} GB floor")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def download_resumable(url: str, dest: str, sha256: str, user_consented: bool = False, floor_gb: float = DISK_FLOOR_GB,
                       chunk: int = 1 << 20) -> str:
    """HTTP Range-resumable download to dest(+.part), disk-floor checked, sha256 verified before final rename."""
    if not user_consented:
        raise ConsentRequired("model downloads need explicit user consent")
    dest_p = Path(dest); part = Path(dest + ".part"); dest_p.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        total = int(r.headers.get("Content-Length", 0))
    if total: check_disk_floor(str(dest_p.parent), max(0, total - have), floor_gb)
    if not (total and have == total):
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req) as r:
            mode = "ab" if (have and r.status == 206) else "wb"
            with open(part, mode) as f:
                for b in iter(lambda: r.read(chunk), b""): f.write(b)
    if sha256_file(str(part)) != sha256:
        part.unlink(missing_ok=True)
        raise IntegrityError(f"sha256 mismatch for {url}; partial file removed")
    os.replace(part, dest_p)
    return str(dest_p)
