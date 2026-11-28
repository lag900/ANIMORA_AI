"""Production Memory: versioned facts, approval, rollback, isolation, continuity checks."""
from __future__ import annotations
import json, re
from .db import now

class ProductionMemory:
    def __init__(self, con, project_id: str):
        self.con, self.pid = con, project_id

    # ---- facts ----
    def _versions(self, key):
        return self.con.execute("SELECT * FROM facts WHERE project_id=? AND key=? ORDER BY version", (self.pid, key)).fetchall()

    def get(self, key):
        r = self.con.execute("SELECT value_json FROM facts WHERE project_id=? AND key=? AND status='approved' ORDER BY version DESC LIMIT 1",
                             (self.pid, key)).fetchone()
        return json.loads(r[0]) if r else None

    def set_fact(self, key: str, value, source: str = "human", rationale: str = "") -> dict:
        """Humans write approved facts. Any other source (AI) can never replace an approved fact: it is stored as
        'proposed' for review. If no approved fact exists, AI facts are also 'proposed' until approved."""
        vs = self._versions(key)
        ver = (vs[-1]["version"] + 1) if vs else 1
        status = "approved" if source == "human" else "proposed"
        self.con.execute("INSERT INTO facts(project_id,key,version,value_json,status,source,rationale,created_at) VALUES (?,?,?,?,?,?,?,?)",
                         (self.pid, key, ver, json.dumps(value), status, source, rationale, now()))
        self.con.commit()
        conflict = status == "proposed" and self.get(key) not in (None, value)
        return {"version": ver, "status": status, "conflict_with_approved": conflict}

    def approve(self, key: str, version: int):
        cur = self.con.execute("UPDATE facts SET status='approved' WHERE project_id=? AND key=? AND version=? AND status='proposed'",
                               (self.pid, key, version))
        if cur.rowcount != 1:
            raise KeyError(f"no proposed version {version} for {key}")
        self.con.commit()

    def proposals(self):
        return [dict(r) for r in self.con.execute("SELECT key,version,value_json,source FROM facts WHERE project_id=? AND status='proposed'", (self.pid,))]

    def rollback(self, key: str, to_version: int) -> int:
        r = self.con.execute("SELECT value_json FROM facts WHERE project_id=? AND key=? AND version=?", (self.pid, key, to_version)).fetchone()
        if not r:
            raise KeyError(f"{key} has no version {to_version}")
        ver = self._versions(key)[-1]["version"] + 1
        self.con.execute("INSERT INTO facts(project_id,key,version,value_json,status,source,rationale,created_at) VALUES (?,?,?,?,'approved','human',?,?)",
                         (self.pid, key, ver, r[0], f"rollback to v{to_version}", now()))
        self.con.commit()
        return ver

    def history(self, key):
        return [(r["version"], r["status"], json.loads(r["value_json"])) for r in self._versions(key)]

    def relevant(self, text: str, limit: int = 10) -> dict:
        """Retrieve only approved facts whose key or value shares tokens with the task text (keyword retrieval;
        embedding retrieval is planned, see capability matrix)."""
        toks = set(re.findall(r"\w+", text.lower()))
        out = {}
        for r in self.con.execute("SELECT DISTINCT key FROM facts WHERE project_id=? AND status='approved'", (self.pid,)):
            k = r[0]; v = self.get(k)
            kt = set(re.findall(r"\w+", (k + " " + json.dumps(v, ensure_ascii=False)).lower()))
            score = len(toks & kt)
            if score: out[k] = (score, v)
        top = sorted(out.items(), key=lambda kv: -kv[1][0])[:limit]
        return {k: v for k, (s, v) in top}

    # ---- continuity ----
    def record_state(self, entity: str, shot_index: int, attr: str, value, change_reason: str | None = None):
        self.con.execute("INSERT INTO entity_states(project_id,entity,shot_index,attr,value_json,change_reason) VALUES (?,?,?,?,?,?)",
                         (self.pid, entity, shot_index, attr, json.dumps(value), change_reason))
        self.con.commit()

    def continuity_conflicts(self) -> list[dict]:
        """Attribute changes between consecutive recorded shots with no declared reason."""
        rows = self.con.execute("SELECT entity,attr,shot_index,value_json,change_reason FROM entity_states WHERE project_id=? ORDER BY entity,attr,shot_index",
                                (self.pid,)).fetchall()
        out, prev = [], {}
        for r in rows:
            k = (r["entity"], r["attr"])
            if k in prev and prev[k]["value_json"] != r["value_json"] and not r["change_reason"]:
                out.append({"entity": r["entity"], "attr": r["attr"], "from_shot": prev[k]["shot_index"], "to_shot": r["shot_index"],
                            "from": json.loads(prev[k]["value_json"]), "to": json.loads(r["value_json"])})
            prev[k] = r
        return out
