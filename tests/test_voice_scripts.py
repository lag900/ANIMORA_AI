import importlib.util, re, sys
from pathlib import Path
def load(n):
    p = Path(__file__).resolve().parents[1] / "scripts" / n
    s = importlib.util.spec_from_file_location(n[:-3], p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def test_download_plan_pinned():
    m = load("get_egyptian_voice.py")
    assert all(re.fullmatch(r"[0-9a-f]{40}", r[1]) for r in (m.NAMAA, m.BASE))
    assert all(f[3] is None or re.fullmatch(r"[0-9a-f]{64}", f[3]) for f in m.FILES)
    assert 3.0e9 < sum(f[2] for f in m.FILES) < 3.5e9

def test_refuses_below_disk_floor(tmp_path, monkeypatch):
    import shutil, pytest
    m = load("get_egyptian_voice.py")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 5e9})())
    monkeypatch.setattr(sys, "argv", ["x", "--dest", str(tmp_path), "--yes"])
    with pytest.raises(SystemExit) as e: m.main()
    assert "Refusing" in str(e.value) and not list(tmp_path.iterdir())

def test_declined_consent_downloads_nothing(tmp_path, monkeypatch):
    import shutil, pytest, builtins
    m = load("get_egyptian_voice.py")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 500e9})())
    monkeypatch.setattr(builtins, "input", lambda *_: "no"); monkeypatch.setattr(sys, "argv", ["x", "--dest", str(tmp_path)])
    with pytest.raises(SystemExit) as e: m.main()
    assert "Cancelled" in str(e.value) and not list(tmp_path.iterdir())
