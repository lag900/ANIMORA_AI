import pytest
from animora import hardware, planner, gpu
from animora.hardware import HardwareReport, GPU

SMI = "NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 5900, 595.99.02, 8.9\n"  # parser fixture copied from the user's stated specs, NOT a measurement

def rep(*vram):
    return HardwareReport(8, 16000, 7000, 50, [GPU(f"g{i}", v, v - 200, "x") for i, v in enumerate(vram)])

def test_parse_nvidia_smi():
    g = hardware.parse_nvidia_smi_csv(SMI)[0]
    assert (g.vram_total_mb, g.driver, g.compute_cap) == (6141, "595.99.02", "8.9")

def test_detect_without_gpu_is_honest():
    r = hardware.detect(runner=lambda cmd, timeout=10: None)
    assert not r.has_gpu and r.tier() == "cpu-only" and r.cpu_cores >= 1 and r.notes

def test_detect_with_injected_nvidia_smi():
    def runner(cmd, timeout=10):
        if "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap" in cmd: return SMI
        if cmd == ["nvidia-smi"]: return "| NVIDIA-SMI 595.99.02   Driver Version: 595.99.02   CUDA Version: 13.2 |"
        return None
    r = hardware.detect(runner=runner)
    assert r.gpus[0].vram_total_mb == 6141 and r.cuda_version == "13.2" and r.tier() == "low"

def test_model_selection_adapts_to_vram_without_code_change():
    small = planner.select_model("llm", 6141)
    big = planner.select_model("llm", 24000)
    assert small.vram_mb <= 6141 * planner.SAFETY and big.quality > small.quality
    c = planner.select_model("llm", 6141)
    assert (c.model_id, c.quant) == ("llm-qwen3-4b", "q4_k_m")

def test_video_settings_scale_with_vram_and_stay_under_budget():
    a = planner.safe_video_settings(6141, "vid-ltx-video-2b", fps=24, want_seconds=2)
    b = planner.safe_video_settings(24000, "vid-ltx-video-2b", fps=24, want_seconds=2)
    assert a["estimated_vram_mb"] <= 6141 * planner.SAFETY and b["estimated_vram_mb"] <= 24000 * planner.SAFETY
    assert b["width"] * b["height"] >= a["width"] * a["height"] and a["estimate"] is True

def test_video_settings_none_when_model_cannot_fit():
    assert planner.safe_video_settings(3000, "vid-wan2.1-14b") is None

def test_calibration_overrides_estimate():
    c = planner.safe_video_settings(6141, "vid-ltx-video-2b", calibration={"mb_per_mpx_frame": 5.0})
    assert c["estimate"] is False

def test_multi_gpu_placement_uses_largest_free_gpu():
    p = planner.plan_placement(rep(6000, 24000), ["image", "video"])
    assert p["assignments"]["video"].gpu_index == 1 and p["gpus"] == 2

def test_alternatives_when_limited():
    a = planner.recommend_alternatives(rep(6141), "vid-wan2.1-14b")
    assert not a["fits"] and a["upgrade_hint"]
    assert a["alternative"] is None and "Blender" in a["fallback"]  # 5.9 GB free: no video model fits, falls back to Blender
    big = planner.recommend_alternatives(rep(12000), "vid-wan2.1-14b")
    assert big["alternative"]["model_id"] == "vid-ltx-video"

def test_cpu_benchmark_is_measured():
    b = planner.cpu_benchmark(n=256, repeats=1)
    assert b["gflops"] > 0 and b["seconds"] > 0

# ---- GPU manager ----
def test_sequential_loading_evicts_lru():
    m = gpu.GPUResourceManager(6141, reserve_mb=1000)  # budget 5141
    m.acquire("llm", 3000, lambda: "L"); m.acquire("img", 3000, lambda: "I")
    assert list(m.loaded) == ["img"] and "unload:llm" in m.events

def test_model_larger_than_budget_rejected():
    with pytest.raises(gpu.InsufficientVRAM):
        gpu.GPUResourceManager(6141).acquire("big", 9000, lambda: 1)

def test_oom_recovery_is_bounded():
    m = gpu.GPUResourceManager(8000, max_oom_retries=2); calls = []
    def always_oom(): calls.append(1); raise RuntimeError("CUDA out of memory")
    with pytest.raises(gpu.OOMRecoveryFailed): m.acquire("x", 1000, always_oom)
    assert len(calls) == 3  # initial + 2 retries, never infinite

def test_oom_then_success_after_unload():
    m = gpu.GPUResourceManager(8000); n = {"c": 0}
    def flaky():
        n["c"] += 1
        if n["c"] == 1: raise gpu.OutOfMemoryError()
        return "ok"
    assert m.acquire("x", 1000, flaky) == "ok" and "oom:x:1" in m.events
