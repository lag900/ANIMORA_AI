import pytest
from PIL import Image
from animora import db
from animora.memory import ProductionMemory
from animora.characters import CharacterStudio, IdentityLocked

def test_ai_cannot_replace_approved_fact(con, pid):
    m = ProductionMemory(con, pid)
    m.set_fact("hoda.hair", "black", "human")
    r = m.set_fact("hoda.hair", "red", "ai-director")
    assert r["status"] == "proposed" and r["conflict_with_approved"]
    assert m.get("hoda.hair") == "black" and len(m.proposals()) == 1
    m.approve("hoda.hair", r["version"]); assert m.get("hoda.hair") == "red"

def test_rollback_and_history(con, pid):
    m = ProductionMemory(con, pid)
    m.set_fact("k", 1); m.set_fact("k", 2); m.rollback("k", 1)
    assert m.get("k") == 1 and [h[0] for h in m.history("k")] == [1, 2, 3]

def test_project_isolation(con, pid):
    other = db.create_project(con, "other")
    ProductionMemory(con, pid).set_fact("secret", "a")
    assert ProductionMemory(con, other).get("secret") is None

def test_relevant_retrieval_only(con, pid):
    m = ProductionMemory(con, pid)
    m.set_fact("hoda.hair", "black"); m.set_fact("world.weather", "rainy")
    assert list(m.relevant("draw hoda hair")) == ["hoda.hair"]

def test_continuity_conflict_detection(con, pid):
    m = ProductionMemory(con, pid)
    m.record_state("Hoda", 1, "shirt", "red"); m.record_state("Hoda", 2, "shirt", "blue")
    m.record_state("Hoda", 3, "shirt", "green", "changed costume")
    c = m.continuity_conflicts()
    assert len(c) == 1 and c[0]["to_shot"] == 2

def _img(path, color, size=(128, 128), box=None):
    im = Image.new("RGB", size, (240, 240, 240))
    im.paste(color, box or (20, 20, 108, 108)); im.save(path); return str(path)

def test_character_identity_lock_and_consistency(con, pid, tmp_path):
    s = CharacterStudio(con, pid)
    cid = s.create("Hoda", {"palette": ["#c83c3c"], "canonical_description": "girl in red"})
    assert cid.startswith("char_")
    ref = _img(tmp_path / "ref.png", (200, 60, 60))
    rid = s.add_reference(cid, "front", ref); s.approve_canonical(cid, [rid])
    with pytest.raises(IdentityLocked): s.update_profile(cid, palette=["#000000"])
    s.update_profile(cid, mood="happy")  # non-identity edits allowed
    good = s.evaluate(cid, _img(tmp_path / "good.png", (198, 62, 58)))
    bad = s.evaluate(cid, _img(tmp_path / "bad.png", (40, 200, 60), box=(0, 0, 128, 64)))
    assert good["passed"] and not bad["passed"] and "identity_deviation" in bad["flags"]
    with pytest.raises(IdentityLocked): s.unlock(cid, "ai")
    s.unlock(cid, "human"); s.update_profile(cid, palette=["#000000"])

def test_cross_project_character_access_denied(con, pid):
    other = db.create_project(con, "o")
    cid = CharacterStudio(con, pid).create("X", {})
    with pytest.raises(KeyError): CharacterStudio(con, other).profile(cid)
