"""AI Director: brief -> requirements -> validated plan -> task DAG, with decision records."""
from __future__ import annotations
import json
from .db import now, new_id
from .llm import LLMBackend, generate_structured
from .schemas import ProductionRequirements, ProductionPlan, Episode, Sequence, Scene, Shot, Mode

SYS_REQ = ("You are the AI Director of an animation studio. Convert the creative brief into production requirements. "
           "Keep dialogue language faithful to the brief (Arabic, Egyptian Arabic or English).")
SYS_PLAN = ("You are the AI Director. Break the requirements into episodes > sequences > scenes > shots. Shot durations must sum to the "
            "target duration. Only use character and environment names from the requirements.")

# Estimated GPU-seconds per task kind: planning constants, replaced by measured benchmarks (scripts/benchmark_*.py).
EST_GPU_SECONDS = {"character_ref": 40, "environment_ref": 40, "shot_render": 120, "shot_qc": 3}

class Director:
    def __init__(self, con, project_id: str, backend: LLMBackend | None = None):
        self.con, self.pid, self.backend = con, project_id, backend

    def interpret_brief(self, brief: str) -> ProductionRequirements:
        if self.backend is None:
            raise RuntimeError("no local LLM backend configured; use rule_based_plan with explicit requirements")
        return generate_structured(self.backend, SYS_REQ, brief, ProductionRequirements)

    def plan(self, req: ProductionRequirements) -> ProductionPlan:
        if self.backend is None:
            raise RuntimeError("no local LLM backend configured")
        return generate_structured(self.backend, SYS_PLAN, req.model_dump_json(), ProductionPlan, max_repairs=2)

    @staticmethod
    def rule_based_plan(req: ProductionRequirements, shot_seconds: float = 5.0) -> ProductionPlan:
        """Deterministic decomposition (no AI): even shots, cycling environments, characters rotated. Used when no LLM is available."""
        n = max(1, round(req.duration_seconds / shot_seconds))
        dur = req.duration_seconds / n
        per_scene = 3
        scenes, shots = [], []
        for i in range(n):
            env = req.environments[(i // per_scene) % len(req.environments)].name
            chars = [c.name for c in req.characters[: 1 + (i % len(req.characters))]]
            shots.append(Shot(id=f"s{i+1:02d}", description=f"{req.logline} (beat {i+1}/{n})", duration_seconds=round(dur, 3),
                              characters=chars, environment=env, camera=["wide", "medium", "close"][i % 3]))
        for j in range(0, n, per_scene):
            scenes.append(Scene(id=f"sc{j//per_scene+1}", title=f"Scene {j//per_scene+1}", shots=shots[j:j + per_scene]))
        ep = Episode(id="e1", title=req.title, sequences=[Sequence(id="q1", title="Main", scenes=scenes)])
        return ProductionPlan(requirements=req, episodes=[ep])

    @staticmethod
    def estimate(plan: ProductionPlan) -> dict:
        shots = plan.shots(); reqs = plan.requirements
        counts = {"character_ref": len(reqs.characters), "environment_ref": len(reqs.environments), "shot_render": len(shots), "shot_qc": len(shots)}
        gpu = sum(EST_GPU_SECONDS[k] * v for k, v in counts.items())
        return {"shots": len(shots), "task_counts": counts, "est_gpu_seconds": gpu,
                "complexity": "low" if len(shots) <= 8 else "medium" if len(shots) <= 40 else "high",
                "basis": "planning constants, not measured; run scripts/benchmark_*.py on target GPU"}

    def decide(self, production_id: str, decision: str, rationale: str, actor: str = "director"):
        self.con.execute("INSERT INTO decisions(production_id,actor,decision,rationale,created_at) VALUES (?,?,?,?,?)",
                         (production_id, actor, decision, rationale, now())); self.con.commit()

    def compile(self, plan: ProductionPlan, mode: Mode = "supervised") -> str:
        """Persist production + task DAG. Plan is validated by pydantic (ids, refs, duration) before any expensive work."""
        plan = ProductionPlan.model_validate(plan.model_dump())
        prod = new_id("prod")
        self.con.execute("INSERT INTO productions VALUES (?,?,?,?,?,?)", (prod, self.pid, mode, "planned", plan.model_dump_json(), now()))
        def task(kind, agent, shot_id=None, params=None, deps=()):
            tid = new_id("t")
            self.con.execute("INSERT INTO tasks(id,production_id,kind,shot_id,agent,params_json,status,updated_at) VALUES (?,?,?,?,?,?,'pending',?)",
                             (tid, prod, kind, shot_id, agent, json.dumps(params or {}), now()))
            for d in deps: self.con.execute("INSERT INTO task_deps VALUES (?,?)", (tid, d))
            return tid
        char_t = {c.name: task("character_ref", "character_designer", params=c.model_dump()) for c in plan.requirements.characters}
        env_t = {e.name: task("environment_ref", "world_builder", params=e.model_dump()) for e in plan.requirements.environments}
        card_t, qc_t = {}, []
        for sh in plan.shots():
            card = task("storyboard_card", "storyboard", sh.id, sh.model_dump()); card_t[sh.id] = card
            render = task("shot_render", "animation_director", sh.id, sh.model_dump(),
                          [card, env_t[sh.environment], *[char_t[c] for c in sh.characters]])
            qc_t.append(task("shot_qc", "quality_assurance", sh.id, {"characters": sh.characters}, [render]))
        task("animatic", "film_editor", params={}, deps=list(card_t.values()))
        task("assemble", "film_editor", params={}, deps=qc_t)
        self.con.commit()
        self.decide(prod, f"compiled plan in {mode} mode", f"{len(plan.shots())} shots; tasks created before any generation")
        return prod
