"""Character Studio: permanent IDs, canonical identity, locking, identity-consistency evaluation."""
from __future__ import annotations
import json
from abc import ABC, abstractmethod
import numpy as np
from PIL import Image
from .db import now, new_id

class IdentityLocked(Exception): pass

class Embedder(ABC):
    name: str
    @abstractmethod
    def embed(self, image_path: str) -> np.ndarray: ...

class ColorLayoutEmbedder(Embedder):
    """Baseline, non-learned embedding: per-cell mean RGB over a 6x6 grid + 4x4x4 color histogram, L2-normalised.
    Measures colour/layout similarity only. It is NOT a face/identity model; swap in CLIP/DINOv2 on GPU (planned)."""
    name = "color-layout-v1"
    def embed(self, image_path):
        im = Image.open(image_path).convert("RGB").resize((96, 96))
        a = np.asarray(im, dtype=np.float32) / 255.0
        grid = a.reshape(6, 16, 6, 16, 3).mean(axis=(1, 3)).ravel()
        q = (a * 3.999).astype(int).reshape(-1, 3)
        hist = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32) / len(q)
        v = np.concatenate([grid, hist * 4])
        return v / (np.linalg.norm(v) + 1e-9)

def cosine(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def palette_coverage(image_path: str, palette_hex: list[str], tol: int = 60) -> float:
    """Fraction of foreground pixels (background = top-left corner colour) within `tol` (RGB euclidean) of any approved palette colour."""
    a = np.asarray(Image.open(image_path).convert("RGB").resize((64, 64)), dtype=np.int32).reshape(-1, 3)
    pal = np.array([[int(h.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)] for h in palette_hex], dtype=np.int32)
    bg = a[0]  # corner pixel = background; coverage is measured on the foreground only
    fg = a[np.linalg.norm(a - bg, axis=1) > tol]
    if len(fg) == 0: return 0.0
    d = np.linalg.norm(fg[:, None, :] - pal[None, :, :], axis=2).min(axis=1)
    return float((d <= tol).mean())

IDENTITY_FIELDS = ("palette", "proportions", "canonical_description")

class CharacterStudio:
    def __init__(self, con, project_id: str, embedder: Embedder | None = None):
        self.con, self.pid, self.embedder = con, project_id, embedder or ColorLayoutEmbedder()

    def create(self, name: str, profile: dict) -> str:
        cid = new_id("char")
        self.con.execute("INSERT INTO characters(id,project_id,name,profile_json,created_at) VALUES (?,?,?,?,?)",
                         (cid, self.pid, name, json.dumps(profile), now()))
        self.con.commit()
        return cid

    def _row(self, cid):
        r = self.con.execute("SELECT * FROM characters WHERE id=? AND project_id=?", (cid, self.pid)).fetchone()
        if not r: raise KeyError(cid)
        return r

    def profile(self, cid) -> dict:
        return json.loads(self._row(cid)["profile_json"])

    def update_profile(self, cid, **changes):
        r = self._row(cid); prof = json.loads(r["profile_json"])
        if r["locked"]:
            bad = [k for k in changes if k in IDENTITY_FIELDS]
            if bad: raise IdentityLocked(f"identity fields {bad} are locked; unlock requires a human")
        prof.update(changes)
        self.con.execute("UPDATE characters SET profile_json=? WHERE id=?", (json.dumps(prof), cid)); self.con.commit()

    def add_reference(self, cid, view: str, image_path: str) -> int:
        self._row(cid)
        emb = self.embedder.embed(image_path)
        cur = self.con.execute("INSERT INTO character_refs(character_id,view,path,embedder,embedding_json) VALUES (?,?,?,?,?)",
                               (cid, view, image_path, self.embedder.name, json.dumps(emb.tolist())))
        self.con.commit(); return cur.lastrowid

    def approve_canonical(self, cid, ref_ids: list[int]):
        """Human approval: marks references canonical and locks identity-defining fields."""
        prof = self.profile(cid)
        for rid in ref_ids:
            self.con.execute("UPDATE character_refs SET approved=1 WHERE id=? AND character_id=?", (rid, cid))
        locked = {k: prof[k] for k in IDENTITY_FIELDS if k in prof}
        self.con.execute("UPDATE characters SET locked=1, locked_json=? WHERE id=?", (json.dumps(locked), cid))
        self.con.commit()

    def unlock(self, cid, actor: str):
        if actor != "human": raise IdentityLocked("only a human can unlock identity")
        self.con.execute("UPDATE characters SET locked=0 WHERE id=?", (cid,)); self.con.commit()

    def evaluate(self, cid, image_path: str, min_similarity: float = 0.9, min_palette: float = 0.5) -> dict:
        refs = self.con.execute("SELECT embedding_json FROM character_refs WHERE character_id=? AND approved=1 AND embedder=?",
                                (cid, self.embedder.name)).fetchall()
        if not refs: raise LookupError("no approved references for this character/embedder")
        e = self.embedder.embed(image_path)
        sim = max(cosine(e, json.loads(r[0])) for r in refs)
        res = {"similarity": round(sim, 4), "embedder": self.embedder.name, "flags": []}
        if sim < min_similarity: res["flags"].append("identity_deviation")
        pal = self.profile(cid).get("palette")
        if pal:
            cov = palette_coverage(image_path, pal); res["palette_coverage"] = round(cov, 4)
            if cov < min_palette: res["flags"].append("palette_deviation")
        res["passed"] = not res["flags"]
        return res
