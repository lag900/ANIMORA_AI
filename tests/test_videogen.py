import pytest
torch = pytest.importorskip("torch"); pytest.importorskip("diffusers")
from PIL import Image
from animora import videogen as vg

def test_frames_and_sizes():
    assert vg.frames_for(2, 24) == 49 and vg.frames_for(2, 25) == 49 and vg.snap32(480) == 480 and vg.snap32(450) == 448

def test_pick_image(tmp_path):
    with pytest.raises(FileNotFoundError): vg.pick_image(str(tmp_path))
    Image.new("RGB", (4, 4)).save(tmp_path / "b.png"); Image.new("RGB", (4, 4)).save(tmp_path / "a.png")
    assert vg.pick_image(str(tmp_path)).name == "a.png"

def test_fit_image_crops_to_aspect():
    im = vg.fit_image(Image.new("RGB", (1000, 400), "red"), 96, 64); assert im.size == (96, 64)

def tiny_pipe():
    from diffusers import LTXConditionPipeline, LTXVideoTransformer3DModel, AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler
    torch.manual_seed(0)
    tr = LTXVideoTransformer3DModel(in_channels=8, out_channels=8, patch_size=1, patch_size_t=1, num_attention_heads=2, attention_head_dim=8, cross_attention_dim=16, num_layers=1, caption_channels=16)
    vae = AutoencoderKLLTXVideo(in_channels=3, out_channels=3, latent_channels=8, block_out_channels=(8, 8, 8, 8), decoder_block_out_channels=(8, 8, 8, 8),
        layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1, 1), spatio_temporal_scaling=(True, True, True, False),
        decoder_spatio_temporal_scaling=(True, True, True, False), decoder_inject_noise=(False,) * 5, upsample_residual=(False,) * 4, upsample_factor=(1,) * 4,
        timestep_conditioning=False, patch_size=1, patch_size_t=1, encoder_causal=True, decoder_causal=False)
    return LTXConditionPipeline(scheduler=FlowMatchEulerDiscreteScheduler(**vg.SCHEDULER_CFG), vae=vae, text_encoder=None, tokenizer=None, transformer=tr)

def test_run_pipeline_wiring_cpu_tiny_random_weights(tmp_path):
    """Wiring only: random weights, so the output is noise. Proves arguments, frame count, size and mp4 muxing work."""
    pipe = tiny_pipe(); emb = torch.randn(1, 8, 16); mask = torch.ones(1, 8, dtype=torch.long)
    frames = vg.run_pipeline(pipe, Image.new("RGB", (80, 60), "blue"), emb, mask, 64, 64, 9, 24, timesteps=[1000, 500, 0.03], decode_timestep=0.0, decode_noise_scale=None)
    assert len(frames) == 9 and frames[0].size == (64, 64)
    out = vg.frames_to_mp4(frames, str(tmp_path / "o.mp4"), 24, str(tmp_path / "f")); assert (tmp_path / "o.mp4").stat().st_size > 0

def test_metrics_cpu(tmp_path):
    m = vg.Metrics()
    with m.stage("x"): pass
    m.save(str(tmp_path / "m.json")); assert m.rows[0]["stage"] == "x" and m.rows[0]["peak_vram_gb"] is None
