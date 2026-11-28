"""Orchestrator: dependency-ordered, checkpointed, idempotent task execution with bounded regeneration."""
from __future__ import annotations
import hashlib, json, time
from dataclasses import dataclass, field
from pathlib import Path
from .db import now
from .schemas import ProductionPlan

APPROVAL_KINDS = {"character_ref", "environment_ref", "animatic"}  # supervised mode checkpoints

class ProviderUnavailable(Exception): pass

@dataclass
class TaskResult:
    output_path: str | None = None
    mocked: bool = False
    quality: dict = field(default_factory=dict)
    passed: bool = True

class Orchestrator:
    def __init__(self, con, production_id: str, handlers: dict, workdir: str, max_regen: int = 3):
        self.con, self.pid, self.handlers, self.work, self.max_regen = con, production_id, handlers, Path(workdir), max_regen
        self.work.mkdir(parents=True, exist_ok=True)
        r = con.execute("SELECT * FROM productions WHERE id=?", (production_id,)).fetchone()
        self.mode = r["mode"]; self.plan = ProductionPlan.model_validate_json(r["plan_json"])

    # ---- state helpers ----
    def _tasks(self): return [dict(r) for r in self.con.execute("SELECT * FROM tasks WHERE production_id=?", (self.pid,))]
    def _deps(self, tid): return [r[0] for r in self.con.execute("SELECT depends_on FROM task_deps WHERE task_id=?", (tid,))]
    def _set(self, tid, **kw):
        kw["updated_at"] = now()
        self.con.execute(f"UPDATE tasks SET {','.join(k+'=?' for k in kw)} WHERE id=?", (*kw.values(), tid)); self.con.commit()
    def state(self): return self.con.execute("SELECT state FROM productions WHERE id=?", (self.pid,)).fetchone()[0]
    def set_state(self, s): self.con.execute("UPDATE productions SET state=? WHERE id=?", (s, self.pid)); self.con.commit()
    def pause(self): self.set_state("paused")
    def cancel(self):
        self.set_state("canceled")
        self.con.execute("UPDATE tasks SET status='canceled' WHERE production_id=? AND status IN ('pending','awaiting_approval','blocked')", (self.pid,)); self.con.commit()
    def resume(self):
        if self.state() == "paused": self.set_state("planned")
    def approve(self, task_id):
        self._set(task_id, status="pending", error="approved")
        self.con.execute("INSERT INTO decisions(production_id,actor,decision,rationale,created_at) VALUES (?,?,?,?,?)",
                         (self.pid, "human", f"approved {task_id}", "checkpoint", now())); self.con.commit()

    def _input_hash(self, t, by_id):
        h = hashlib.sha256(t["params_json"].encode())
        for d in sorted(self._deps(t["id"])):
            h.update((by_id[d]["output_path"] or "").encode()); h.update(str(by_id[d].get("input_hash")).encode())
        return h.hexdigest()

    def _block_dependents(self, failed_id):
        for t in self._tasks():
            if t["status"] in ("pending", "awaiting_approval") and failed_id in self._deps(t["id"]):
                self._set(t["id"], status="blocked", error=f"upstream {failed_id} failed/blocked")
                self._block_dependents(t["id"])

    # ---- execution ----
    def run_task(self, t):
        by_id = {x["id"]: x for x in self._tasks()}
        h = self._input_hash(t, by_id)
        if t["status"] == "succeeded" and t["input_hash"] == h:
            return  # idempotent: unchanged inputs keep the existing output
        self._set(t["id"], status="running", attempts=t["attempts"] + 1)
        t0 = time.perf_counter()
        try:
            handler = self.handlers[t["kind"]]
            inputs = {d: by_id[d] for d in self._deps(t["id"])}
            res: TaskResult = handler(t, inputs, self)
        except Exception as e:
            self._set(t["id"], status="failed", error=f"{type(e).__name__}: {e}")
            self._attempt(t, "failed", time.perf_counter() - t0, str(e)); self._block_dependents(t["id"]); return
        self._attempt(t, "ok" if res.passed else "quality_fail", time.perf_counter() - t0, json.dumps(res.quality))
        if not res.passed:
            self._regen_or_fail(t, res); return
        self._set(t["id"], status="succeeded", input_hash=h, output_path=res.output_path, mocked=int(res.mocked),
                  quality_json=json.dumps(res.quality), error=None)

    def _attempt(self, t, outcome, secs, detail):
        self.con.execute("INSERT INTO task_attempts(task_id,attempt,outcome,seconds,detail,created_at) VALUES (?,?,?,?,?,?)",
                         (t["id"], t["attempts"] + 1, outcome, secs, detail[:500], now())); self.con.commit()

    def _regen_or_fail(self, qc_task, res):
        """Quality failure: targeted regeneration of ONLY the upstream render, bounded by max_regen."""
        render_id = self._deps(qc_task["id"])[0]
        render = self.con.execute("SELECT * FROM tasks WHERE id=?", (render_id,)).fetchone()
        if render["attempts"] < self.max_regen:
            self._set(render_id, status="pending", input_hash=None)
            self._set(qc_task["id"], status="pending", quality_json=json.dumps(res.quality))
            self.con.execute("INSERT INTO decisions(production_id,actor,decision,rationale,created_at) VALUES (?,?,?,?,?)",
                             (self.pid, "director", f"regenerate {render['shot_id']}", f"QC failed: {res.quality}", now())); self.con.commit()
        else:
            self._set(qc_task["id"], status="failed", quality_json=json.dumps(res.quality),
                      error=f"QC still failing after {render['attempts']} renders; needs human decision")
            self._block_dependents(qc_task["id"])

    def run(self, max_steps: int = 10_000) -> dict:
        steps = 0
        while steps < max_steps and self.state() not in ("paused", "canceled"):
            by_id = {x["id"]: x for x in self._tasks()}
            ready = [t for t in by_id.values() if t["status"] == "pending"
                     and all(by_id[d]["status"] == "succeeded" for d in self._deps(t["id"]))]
            if self.mode == "manual":
                break
            progressed = False
            for t in ready:
                if self.mode == "supervised" and t["kind"] in APPROVAL_KINDS and t["error"] != "approved":
                    self._set(t["id"], status="awaiting_approval"); progressed = True; continue
                self.run_task(t); progressed = True; steps += 1
                if self.state() in ("paused", "canceled"): break
            if not progressed: break
        s = self.summary()
        self.set_state(s["state"] if self.state() not in ("paused", "canceled") else self.state())
        return s

    def regenerate_shot(self, shot_id: str, reason: str):
        """Targeted regeneration: invalidate one shot's render/qc and the final assembly only."""
        for t in self._tasks():
            if (t["shot_id"] == shot_id and t["kind"] in ("shot_render", "shot_qc")) or t["kind"] == "assemble":
                self._set(t["id"], status="pending", input_hash=None, attempts=0 if t["kind"] == "shot_render" else t["attempts"])
        self.con.execute("INSERT INTO decisions(production_id,actor,decision,rationale,created_at) VALUES (?,?,?,?,?)",
                         (self.pid, "human", f"regenerate {shot_id}", reason, now())); self.con.commit()
        if self.state() in ("completed", "partial", "failed", "completed_with_mocks"): self.set_state("planned")

    def summary(self) -> dict:
        ts = self._tasks(); c = {}
        for t in ts: c[t["status"]] = c.get(t["status"], 0) + 1
        mocked = any(t["mocked"] for t in ts if t["status"] == "succeeded")
        if c.get("succeeded", 0) == len(ts): state = "completed_with_mocks" if mocked else "completed"
        elif c.get("awaiting_approval"): state = "awaiting_approval"
        elif c.get("failed") or c.get("blocked"): state = "partial" if c.get("succeeded") else "failed"
        else: state = "planned"
        return {"state": state, "counts": c, "mocked_outputs": mocked,
                "failed": [{"id": t["id"], "kind": t["kind"], "shot": t["shot_id"], "error": t["error"]} for t in ts if t["status"] == "failed"],
                "blocked": [t["id"] for t in ts if t["status"] == "blocked"]}

# ---------------- handlers that are real in Milestone 1 ----------------
def default_handlers(provider, workdir: str) -> dict:
    from . import animatic as A
    W = Path(workdir)
    def card(t, deps, orch):
        from .schemas import Shot
        sh = Shot(**json.loads(t["params_json"]))
        return TaskResult(A.render_storyboard_card(sh, str(W / f"{sh.id}_card.png")))
    def animatic(t, deps, orch):
        cards = [(d["output_path"], json.loads(d["params_json"])["duration_seconds"]) for d in deps.values()]
        return TaskResult(A.build_animatic(cards, str(W / "animatic.mp4")))
    def char_ref(t, deps, orch):
        out = provider.generate_reference(json.loads(t["params_json"]), str(W / f"ref_{t['id']}.png"))
        return TaskResult(out["path"], mocked=out.get("mocked", False))
    def shot_render(t, deps, orch):
        out = provider.generate_shot(json.loads(t["params_json"]), {d["kind"] + ":" + d["id"]: d["output_path"] for d in deps.values()},
                                     str(W / f"{t['shot_id']}.mp4"), attempt=t["attempts"])
        return TaskResult(out["path"], mocked=out.get("mocked", False))
    def qc(t, deps, orch):
        render = next(iter(deps.values()))
        ev = provider.evaluate_shot(json.loads(t["params_json"]), render["output_path"])
        return TaskResult(render["output_path"], mocked=bool(render["mocked"]), quality=ev, passed=ev.get("passed", False))
    def assemble(t, deps, orch):
        vids = [d["output_path"] for d in sorted(deps.values(), key=lambda d: d["id"]) ]
        order = {s.id: i for i, s in enumerate(orch.plan.shots())}
        vids = [d["output_path"] for d in sorted(deps.values(), key=lambda d: order[d["shot_id"]])]
        return TaskResult(A.concat_videos(vids, str(W / "final.mp4")), mocked=any(d["mocked"] for d in deps.values()))
    return {"storyboard_card": card, "animatic": animatic, "character_ref": char_ref, "environment_ref": char_ref,
            "shot_render": shot_render, "shot_qc": qc, "assemble": assemble}

class UnavailableProvider:
    """Default provider: honest failure. Real local providers (ComfyUI/Blender) plug in via the same 3 methods."""
    def _no(self): raise ProviderUnavailable("no local generation provider configured (ComfyUI/Blender adapters: see docs/ROADMAP.md M2)")
    def generate_reference(self, spec, out): self._no()
    def generate_shot(self, spec, refs, out, attempt=1): self._no()
    def evaluate_shot(self, spec, path): self._no()
