"""Real CPU end-to-end: Blender render + Piper TTS + SFX + ducked mix + Whisper + SRT + ffmpeg. Prints measurements."""
import json, sys, tempfile, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animora import audio, assemble, blender_pipeline as bp
V = os.environ.get("ANIMORA_VOICES", "/tmp/voices")
spec = json.load(open(sys.argv[1])); spec.pop("frame_limit", None)
w = tempfile.mkdtemp(prefix="animora_e2e_")
res = bp.render(spec, w + "/bl"); print("render", {k: res.get(k) for k in ("frames_rendered", "non_manifold_total")})
shot = spec["shots"][0]["id"]
vid = assemble.frames_to_video(f"{w}/bl/out/{shot}", spec["fps"], w + "/v.mp4")
en = "Hello Mimo, look at the fountain!"
d = audio.piper_tts(en, f"{V}/en_US-lessac-medium.onnx", w + "/en.wav")
audio.synth_sfx("whoosh", w + "/wh.wav"); audio.synth_sfx("boing", w + "/bo.wav"); audio.ambient_pad(w + "/pad.wav", 3)
audio.mix([(w + "/pad.wav", 0), (w + "/wh.wav", 0.1), (w + "/bo.wav", 0.6)], w + "/mix.wav", voice=w + "/en.wav", total=1.0)
segs = audio.transcribe(w + "/en.wav", "tiny", "en"); txt = " ".join(s["text"] for s in segs)
print("EN tts_dur", round(d, 2), "asr:", txt, "sim", round(audio.similarity(txt, en), 3))
srt = audio.write_srt([(0.0, d, en)], w + "/en.srt")
out = assemble.mux(vid, w + "/mix.wav", srt, w + "/final.mp4"); print("final", json.dumps(assemble.probe(out)), out)
ar = "مرحبا يا ميمو، انظر إلى النافورة"
da = audio.piper_tts(ar, f"{V}/ar_JO-kareem-medium.onnx", w + "/ar.wav")
sa = audio.transcribe(w + "/ar.wav", "base", "ar"); ta = " ".join(s["text"] for s in sa)
print("AR(ar_JO) tts_dur", round(da, 2), "asr:", ta, "sim", round(audio.similarity(ta, ar), 3))
srta = audio.write_srt([(0.0, 1.0, ar)], w + "/ar.srt")
oa = assemble.mux(vid, None, srta, w + "/final_ar.mp4"); print("ar video", oa)
