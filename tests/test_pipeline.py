import hashlib, pytest
from animora import pipeline, animatic
from animora.director import Director
from animora.testing import MockProvider
from animora.pipeline import Orchestrator, default_handlers, UnavailableProvider

def make(con, pid, req, tmp_path, provider, mode="autonomous", **kw):
    prod = Director(con, pid).compile(Director.rule_based_plan(req), mode)
    return Orchestrator(con, prod, default_handlers(provider, str(tmp_path)), str(tmp_path), **kw), prod

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def test_real_animatic_has_correct_duration(con, pid, req, tmp_path):
    o, prod = make(con, pid, req, tmp_path, UnavailableProvider())
    o.run()
    row = con.execute("SELECT output_path,status FROM tasks WHERE production_id=? AND kind='animatic'", (prod,)).fetchone()
    assert row["status"] == "succeeded"
    assert abs(animatic.probe_duration(row["output_path"]) - 30.0) < 1.0

def test_no_provider_fails_honestly_and_blocks_downstream(con, pid, req, tmp_path):
    o, prod = make(con, pid, req, tmp_path, UnavailableProvider()); s = o.run()
    assert s["state"] == "partial" and s["failed"] and s["blocked"]
    assert not (tmp_path / "final.mp4").exists()
    assert "ProviderUnavailable" in s["failed"][0]["error"]

def test_mock_run_never_reports_plain_success(con, pid, req, tmp_path):
    o, prod = make(con, pid, req, tmp_path, MockProvider()); s = o.run()
    assert s["state"] == "completed_with_mocks" and s["mocked_outputs"]
    assert animatic.probe_duration(str(tmp_path / "final.mp4")) == pytest.approx(30, abs=1.5)

def test_targeted_regeneration_keeps_other_shots(con, pid, req, tmp_path):
    mp = MockProvider(); o, prod = make(con, pid, req, tmp_path, mp); o.run()
    before = {s: sha(str(tmp_path / f"{s}.mp4")) for s in ("s01", "s02", "s03")}
    calls = dict(mp.shot_calls)
    o.regenerate_shot("s02", "test"); o.run()
    assert mp.shot_calls["s02"] == calls["s02"] + 1
    assert all(mp.shot_calls[s] == calls[s] for s in calls if s != "s02")  # untouched shots never re-rendered
    assert sha(str(tmp_path / "s01.mp4")) == before["s01"] and sha(str(tmp_path / "s03.mp4")) == before["s03"]

def test_qc_failure_triggers_bounded_targeted_regen(con, pid, req, tmp_path):
    mp = MockProvider(fail_qc={"s03": 2}); o, prod = make(con, pid, req, tmp_path, mp); s = o.run()
    assert mp.shot_calls["s03"] == 3 and mp.shot_calls["s01"] == 1 and s["state"] == "completed_with_mocks"

def test_regen_loop_is_capped_and_partial_output_preserved(con, pid, req, tmp_path):
    mp = MockProvider(fail_qc={"s03": 99}); o, prod = make(con, pid, req, tmp_path, mp, max_regen=3); s = o.run()
    assert mp.shot_calls["s03"] == 3 and s["state"] == "partial"
    assert (tmp_path / "s01.mp4").exists() and not (tmp_path / "final.mp4").exists()
    assert any("needs human" in (f["error"] or "") for f in s["failed"])

def test_idempotent_rerun_does_no_work(con, pid, req, tmp_path):
    mp = MockProvider(); o, prod = make(con, pid, req, tmp_path, mp); o.run(); calls = dict(mp.shot_calls)
    o.set_state("planned"); o.run(); assert mp.shot_calls == calls

def test_supervised_mode_waits_for_approval(con, pid, req, tmp_path):
    o, prod = make(con, pid, req, tmp_path, MockProvider(), "supervised"); s = o.run()
    assert s["state"] == "awaiting_approval"
    for t in con.execute("SELECT id FROM tasks WHERE production_id=? AND status='awaiting_approval'", (prod,)).fetchall(): o.approve(t[0])
    o.run()
    for t in con.execute("SELECT id FROM tasks WHERE production_id=? AND status='awaiting_approval'", (prod,)).fetchall(): o.approve(t[0])
    assert o.run()["state"] == "completed_with_mocks"

def test_manual_mode_runs_nothing(con, pid, req, tmp_path):
    o, prod = make(con, pid, req, tmp_path, MockProvider(), "manual"); o.run()
    assert con.execute("SELECT count(*) FROM tasks WHERE production_id=? AND status!='pending'", (prod,)).fetchone()[0] == 0

def test_pause_and_cancel(con, pid, req, tmp_path):
    o, prod = make(con, pid, req, tmp_path, MockProvider()); o.pause(); o.run()
    assert con.execute("SELECT count(*) FROM tasks WHERE production_id=? AND status='succeeded'", (prod,)).fetchone()[0] == 0
    o.resume(); o.cancel(); o.run(); assert o.state() == "canceled"
