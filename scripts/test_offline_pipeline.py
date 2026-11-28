#!/usr/bin/env python3
"""Offline pipeline check: blocks outbound sockets, then compiles a plan and runs the REAL parts (storyboard cards, animatic).
Generation tasks must fail honestly (no provider). Never fakes generation."""
import sys, socket, tempfile; sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from _common import finish
def _blocked(*a, **k): raise RuntimeError("network access attempted while offline test active")
socket.socket.connect = _blocked
from animora import db, director, pipeline
from animora.schemas import *
con = db.connect(); pid = db.create_project(con, "offline")
req = ProductionRequirements(title="T", logline="Two friends find a lantern", language="ar-EG", style="cartoon", audience="kids", emotional_goal="wonder", duration_seconds=30,
        characters=[CharacterSpec(name="A", description="x"), CharacterSpec(name="B", description="y")], environments=[EnvironmentSpec(name="Yard", description="z")])
plan = director.Director.rule_based_plan(req); prod = director.Director(con, pid).compile(plan, "autonomous")
w = tempfile.mkdtemp(); o = pipeline.Orchestrator(con, prod, pipeline.default_handlers(pipeline.UnavailableProvider(), w), w)
s = o.run()
ok = s["state"] == "failed" or s["state"] == "partial"
real = con.execute("SELECT count(*) FROM tasks WHERE production_id=? AND status='succeeded' AND kind IN ('storyboard_card','animatic')", (prod,)).fetchone()[0]
finish("test_offline_pipeline", "CPU Validated" if ok and real > 0 else "Failed", {"summary_state": s["state"], "real_tasks_succeeded": real, "generation_failed_honestly": len(s["failed"]) > 0, "counts": s["counts"]})
