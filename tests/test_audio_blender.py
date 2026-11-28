import shutil, wave, os, pytest
from animora import audio, assemble, blender_pipeline as bp

def test_sfx_and_pad(tmp_path):
    for k in ("whoosh", "boing", "footstep", "chime", "pop"):
        p = audio.synth_sfx(k, str(tmp_path / f"{k}.wav")); assert audio.wav_duration(p) > 0.1
    with pytest.raises(ValueError): audio.synth_sfx("nope", str(tmp_path / "x.wav"))

def test_srt_and_similarity(tmp_path):
    p = audio.write_srt([(0, 1.5, "hi"), (61.25, 62, "مرحبا")], str(tmp_path / "a.srt"))
    t = open(p, encoding="utf-8").read(); assert "00:01:01,250 --> 00:01:02,000" in t and "مرحبا" in t
    assert audio.similarity("Hello, World!", "hello world") == 1.0

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_mix_ducking(tmp_path):
    audio.synth_sfx("chime", str(tmp_path / "c.wav")); audio.ambient_pad(str(tmp_path / "p.wav"), 1)
    out = audio.mix([(str(tmp_path / "p.wav"), 0), (str(tmp_path / "c.wav"), 0.2)], str(tmp_path / "m.wav"), voice=str(tmp_path / "c.wav"), total=1.0)
    assert os.path.getsize(out) > 1000

@pytest.mark.skipif(not os.path.exists("/tmp/voices/en_US-lessac-medium.onnx"), reason="piper voice missing")
def test_piper(tmp_path):
    pytest.importorskip("piper")
    assert audio.piper_tts("Hello there", "/tmp/voices/en_US-lessac-medium.onnx", str(tmp_path / "s.wav")) > 0.5

@pytest.mark.skipif(not bp.find_blender(), reason="blender missing")
def test_blender_render(tmp_path):
    spec = {"fps": 12, "resolution": [160, 90], "engine": "CYCLES", "samples": 4, "device": "cpu",
            "environment": {"name": "t", "ground": "#d9c9a3", "props": []},
            "characters": [{"name": "A", "kind": "fox", "colors": {"body": "#f28a30"}, "start": [0, 0, 0]}],
            "shots": [{"id": "s01", "frames": 2, "camera": {"preset": "medium"}, "actions": {"A": "idle"}}]}
    res = bp.render(spec, str(tmp_path)); assert res["non_manifold_total"] == 0
    assert len(list((tmp_path / "out" / "s01").glob("frame_*.png"))) == 2
