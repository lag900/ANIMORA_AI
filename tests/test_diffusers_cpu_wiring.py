"""Runs the REAL diffusers code path on CPU with a tiny random-weight SD model (hf-internal-testing/tiny-sd-pipe).
This validates that ImageGenerator wiring (savers, generator seeding, metadata, determinism) works with real diffusers.
It says NOTHING about SDXL/SD1.5 quality, CUDA, offload, or IP-Adapter. Skipped if the tiny model cannot be fetched."""
import json, pytest
diffusers = pytest.importorskip("diffusers")
from animora.imagegen import ImageGenerator, GenParams

@pytest.fixture(scope="module")
def tiny():
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download("hf-internal-testing/tiny-sd-pipe", allow_patterns=["*.json", "*.txt", "*.safetensors"])
    except Exception as e:
        pytest.skip(f"tiny model unavailable: {e}")

def loader_for(path):
    def load(key, with_ip, dtype):
        return diffusers.StableDiffusionPipeline.from_pretrained(path, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    return load

def test_real_diffusers_generate_cpu_deterministic(tiny, tmp_path):
    g = ImageGenerator(str(tmp_path), loader=loader_for(tiny))
    p = GenParams("a cartoon fox", width=64, height=64, steps=2, seed=7, model="sd15", guidance=1.0)
    a = g.generate(p, str(tmp_path / "a.png")); b = g.generate(p, str(tmp_path / "b.png"))
    assert a["image_sha256"] == b["image_sha256"]  # same seed -> identical image
    c = g.generate(GenParams(**{**p.__dict__, "seed": 8}), str(tmp_path / "c.png"))
    assert c["image_sha256"] != a["image_sha256"]
    meta = json.loads((tmp_path / "a.png.json").read_text())
    assert meta["device"] == "cpu" and meta["validated_on_gpu"] is False and meta["memory_savers"]["enable_vae_tiling"] is True
    assert meta["resources"]["peak_rss_mb"] > 0 and meta["generate_seconds"] > 0 and meta["versions"]["diffusers"]
    assert g.gpu.events.count("load:sd15|ip=False") == 1  # pipeline reused, not reloaded
