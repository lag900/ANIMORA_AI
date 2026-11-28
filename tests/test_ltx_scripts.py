import importlib.util, re, sys, shutil, builtins, pytest
from pathlib import Path
def load(n):
    p = Path(__file__).resolve().parents[1] / "scripts" / n
    s = importlib.util.spec_from_file_location(n[:-3], p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def test_plan_pinned_and_sized():
    m = load("get_ltx_i2v.py")
    assert all(re.fullmatch(r"[0-9a-f]{40}", r[1]) for r in (m.LTX, m.T5)) and all(f[3] is None or re.fullmatch(r"[0-9a-f]{64}", f[3]) for f in m.FILES)
    assert 15.5e9 < sum(f[2] for f in m.FILES) < 17.5e9

def test_disk_floor_and_consent(tmp_path, monkeypatch):
    m = load("get_ltx_i2v.py")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 20e9})()); monkeypatch.setattr(sys, "argv", ["x", "--dest", str(tmp_path), "--yes"])
    with pytest.raises(SystemExit) as e: m.main()
    assert "Refusing" in str(e.value)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 500e9})()); monkeypatch.setattr(builtins, "input", lambda *_: "no"); monkeypatch.setattr(sys, "argv", ["x", "--dest", str(tmp_path)])
    with pytest.raises(SystemExit) as e: m.main()
    assert "Cancelled" in str(e.value) and not list(tmp_path.iterdir())
