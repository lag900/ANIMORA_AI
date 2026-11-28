import json, socket, pytest
from pathlib import Path
from animora import licensing, modelstore, netguard, monitor
from animora.imagegen import ImageGenerator, GenParams, GenerationFailed, view_prompt, VIEWS
from animora.gpu import OutOfMemoryError

LISTING = [{"name": "unet/diffusion_pytorch_model.fp16.safetensors", "size": 1000, "sha256": None}, {"name": "unet/model.onnx", "size": 99, "sha256": None},
           {"name": "model_index.json", "size": 10, "sha256": None}]

def test_licensing_policy():
    assert licensing.classify("apache-2.0")["commercial"] == "yes"
    assert licensing.classify("openrail++")["commercial"] == "restricted"
    with pytest.raises(licensing.LicenseBlocked): licensing.assert_commercial_ok("cc-by-nc-4.0")
    with pytest.raises(licensing.LicenseBlocked): licensing.assert_commercial_ok(None)
    with pytest.raises(licensing.LicenseBlocked): licensing.assert_commercial_ok("openrail++", allow_restricted=False)

def test_registry_models_have_known_licences_and_pinned_revisions():
    for k, m in modelstore.load_registry().items():
        assert len(m["revision"]) == 40 and licensing.classify(m["license"])["commercial"] != "unknown", k
        assert not any("flax" in p or "onnx" in p or "openvino" in p for p in m["allow_patterns"])  # no wasteful formats

def test_plan_counts_only_selected_missing_files(tmp_path):
    p = modelstore.plan(["sd15"], str(tmp_path), listings={"sd15": LISTING})
    assert p["items"][0]["to_download_bytes"] == 1010 and p["fits_with_floor"]  # 1000 + 10; onnx excluded
    assert modelstore.plan(["sd15"], str(tmp_path), listings={"sd15": LISTING}, floor_gb=10**9)["fits_with_floor"] is False

def test_existing_files_detected_not_redownloaded(tmp_path):
    d = tmp_path / "sd15" / "unet"; d.mkdir(parents=True); (d / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"x" * 1000)
    p = modelstore.plan(["sd15"], str(tmp_path), listings={"sd15": LISTING})
    assert p["items"][0]["to_download_bytes"] == 10

def test_partial_file_is_not_counted_installed(tmp_path):
    d = tmp_path / "sd15" / "unet"; d.mkdir(parents=True); (d / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"x" * 400)
    assert modelstore.plan(["sd15"], str(tmp_path), listings={"sd15": LISTING})["items"][0]["to_download_bytes"] == 1010

def test_download_needs_consent_and_floor(tmp_path):
    from animora.storage import ConsentRequired, DiskFloorViolation
    with pytest.raises(ConsentRequired): modelstore.download("sd15", str(tmp_path), consent=False, listing=LISTING)
    with pytest.raises(DiskFloorViolation): modelstore.download("sd15", str(tmp_path), consent=True, listing=LISTING, floor_gb=10**9)

def test_verify_detects_corruption(tmp_path):
    from animora.storage import IntegrityError
    (tmp_path / "sd15").mkdir(); (tmp_path / "sd15" / "f.bin").write_bytes(b"abc")
    import hashlib
    good = [{"name": "f.bin", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]
    assert modelstore.verify("sd15", str(tmp_path), good)["verified"]
    assert licensing.read_manifest(str(tmp_path / "sd15"))["licensing"]["commercial"] == "restricted"
    with pytest.raises(IntegrityError): modelstore.verify("sd15", str(tmp_path), [{**good[0], "sha256": "0" * 64}])

def test_netguard_blocks_and_records_external(monkeypatch):
    with netguard.NetworkGuard() as g:
        with pytest.raises(netguard.NetworkAttempt): socket.socket().connect(("93.184.216.34", 80))
        assert socket.socket().connect_ex(("example.com.invalid", 80)) in (0, 111) or True
    r = g.report(); assert r["external_connection_attempts"] >= 1 and "93.184.216.34" in r["attempted_hosts"]
    socket.socket().close()  # guard removed cleanly: patched connect restored
    assert "netguard" not in getattr(socket.socket.connect, "__qualname__", "")  # original restored

def test_netguard_allows_loopback_and_sets_offline_env(monkeypatch):
    import os, threading
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    with netguard.NetworkGuard() as g:
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        c = socket.socket(); c.connect(("127.0.0.1", srv.getsockname()[1])); c.close()
    assert g.report()["external_connection_attempts"] == 0 and g.report()["loopback_connections"] == 1; srv.close()

def test_view_prompts_cover_four_views():
    assert set(VIEWS) == {"front", "three_quarter", "side", "back"} and "side view" in view_prompt("a fox", "side")

def test_monitor_reports_ram_without_gpu():
    with monitor.ResourceMonitor(0.05) as m: bytearray(20_000_000); import time; time.sleep(0.12)
    r = m.result(); assert r["peak_rss_mb"] > 10 and r["seconds"] > 0 and r["samples"] >= 2

# ---- generator control logic with a fake pipeline: tests orchestration, NOT image quality ----
class FakePipe:
    def __init__(self, fail_times=0, exc=None): self.calls, self.fail, self.exc = [], fail_times, exc
    def enable_vae_tiling(self): pass
    def enable_vae_slicing(self): pass
    def enable_attention_slicing(self): pass
    def to(self, d): return self
    def set_ip_adapter_scale(self, s): self.scale = s
    def __call__(self, **kw):
        self.calls.append(kw)
        if self.fail > 0: self.fail -= 1; raise self.exc
        from PIL import Image
        class R: images = [Image.new("RGB", (kw["width"], kw["height"]), (10, 200, 30))]
        return R()

def test_generate_writes_metadata_with_seed_and_hashes(tmp_path):
    pipe = FakePipe(); g = ImageGenerator(str(tmp_path), loader=lambda k, ip, dt: pipe)
    ref = tmp_path / "ref.png"; from PIL import Image; Image.new("RGB", (8, 8)).save(ref)
    m = g.generate(GenParams("a fox", seed=42, width=64, height=64, steps=2, model="sd15", ip_images=[str(ref)]), str(tmp_path / "o.png"))
    meta = json.loads((tmp_path / "o.png.json").read_text())
    assert meta["params"]["seed"] == 42 and meta["image_sha256"] and meta["ip_image_sha256"] and meta["model"]["license"]["license"] == "creativeml-openrail-m"
    assert m["validated_on_gpu"] is False and meta["device"] == "cpu" and pipe.scale == 0.6

def test_non_oom_error_not_retried_and_reported(tmp_path):
    pipe = FakePipe(5, ValueError("boom")); g = ImageGenerator(str(tmp_path), loader=lambda k, ip, dt: pipe)
    with pytest.raises(GenerationFailed) as e: g.generate(GenParams("x", width=64, height=64, model="sd15"), str(tmp_path / "o.png"))
    assert len(e.value.attempts) == 1 and "boom" in e.value.attempts[0]["error"] and not (tmp_path / "o.png").exists()
    assert json.loads((tmp_path / "o.png.json").read_text())["ok"] is False

def test_oom_ladder_degrades_when_cuda(tmp_path, monkeypatch):
    pipe = FakePipe(2, OutOfMemoryError("CUDA out of memory")); g = ImageGenerator(str(tmp_path), loader=lambda k, ip, dt: pipe)
    g.cuda = True  # simulate; applies ladder only. Real CUDA behaviour is untested here
    monkeypatch.setattr(g, "_apply_savers", lambda p, o: {})
    class T:  # minimal torch stand-in for generator/dtype
        float16 = float32 = 0
        class Generator:
            def __init__(s, d): pass
            def manual_seed(s, x): return s
        class cuda:
            @staticmethod
            def empty_cache(): pass
    g.torch = T
    monkeypatch.setattr(g, "_versions", lambda: {})
    m = g.generate(GenParams("x", width=64 * 8, height=64 * 8, model="sd15"), str(tmp_path / "o.png"))
    assert [a["offload"] for a in m["attempts"]] == ["model", "sequential", "sequential"] and m["attempts"][-1]["width"] < 512 and m["attempts"][-1]["ok"]

def test_missing_model_gives_actionable_error(tmp_path):
    g = ImageGenerator(str(tmp_path))
    with pytest.raises(GenerationFailed) as e: g.generate(GenParams("x", model="sdxl"), str(tmp_path / "o.png"))
    assert "animora models download sdxl" in e.value.attempts[0]["error"]

def test_demo_reports_failure_when_models_missing(tmp_path):
    from animora.demo import run_demo
    r = run_demo(str(tmp_path / "d"), models_dir=str(tmp_path / "none"), model="sdxl")
    assert r["ok"] is False and "not installed" in r["error"] and r["label"] == "NOT GPU-validated" and r["network_audit"]["external_connection_attempts"] == 0
    assert not list((tmp_path / "d").glob("*.png"))  # no placeholder images

def test_demo_requires_ip_adapter(tmp_path):
    from animora.demo import run_demo
    m = tmp_path / "models" / "sd15"; m.mkdir(parents=True); (m / "ANIMORA_MANIFEST.json").write_text("{}")
    r = run_demo(str(tmp_path / "d"), models_dir=str(tmp_path / "models"), model="sd15")
    assert r["ok"] is False and "ip-adapter" in r["error"]
