import hashlib, math, struct, wave, pytest
from animora.voices import *

def mk_consent(tmp_path, commercial=True):
    f = tmp_path / "release.pdf"; f.write_bytes(b"signed")
    return Consent("Ahmed", "2026-11-01", ["animora_project"], commercial, str(f), hashlib.sha256(b"signed").hexdigest())

def V(**k):
    d = dict(voice_id="v1", engine="piper", model_ref="x.onnx", language="en", dialect="en-US", persona="old man"); d.update(k); return Voice(**d)

def test_noncommercial_engine_rejected():
    r = VoiceRegistry(commercial=True)
    for e in ("xtts_v2", "mms_tts_ara", "habibi_f5_arabic"):
        with pytest.raises(VoiceError): r.add(V(engine=e))

def test_piper_unverified_licence_is_not_true():
    # Piper voice licences are per dataset and unverified => strict commercial mode refuses
    with pytest.raises(VoiceError): VoiceRegistry(commercial=True).add(V())
    VoiceRegistry(commercial=False).add(V())

def test_clone_needs_consent(tmp_path):
    r = VoiceRegistry(commercial=True)
    with pytest.raises(VoiceError): r.add(V(engine="rvc"))
    r.add(V(engine="rvc", consent=mk_consent(tmp_path)))
    with pytest.raises(VoiceError): r.add(V(voice_id="v2", engine="rvc", consent=mk_consent(tmp_path, commercial=False)))

def test_consent_tamper_and_revoke(tmp_path):
    c = mk_consent(tmp_path); (tmp_path / "release.pdf").write_bytes(b"edited")
    with pytest.raises(VoiceError): VoiceRegistry().add(V(engine="rvc", consent=c))
    c2 = mk_consent(tmp_path.joinpath()); (tmp_path / "release.pdf").write_bytes(b"signed")
    r = VoiceRegistry(); r.add(V(engine="rvc", consent=c2)); r.revoke("v1")
    with pytest.raises(VoiceError): r.voices["v1"].consent.validate(False)

def test_egyptian_claim_needs_validated_engine():
    with pytest.raises(VoiceError): VoiceRegistry(commercial=False).add(V(dialect="ar-EG"))

def test_assign_save_load(tmp_path, ):
    p = tmp_path / "reg.json"; r = VoiceRegistry(str(p), commercial=False); r.add(V()); r.assign_character("Mimo", "v1")
    with pytest.raises(VoiceError): r.assign_character("Mimo", "v1")
    r.save(); r2 = VoiceRegistry(str(p), commercial=False); assert r2.voice_for("Mimo").persona == "old man"
    with pytest.raises(VoiceError): r2.voice_for("Nobody")

def test_vary_voice_changes_pitch(tmp_path):
    pytest.importorskip("pyworld"); import numpy as np, pyworld as pw
    sr = 16000; t = np.arange(2 * sr) / sr
    x = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 20)) * 0.2
    src = tmp_path / "a.wav"
    with wave.open(str(src), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype(np.int16).tobytes())
    def med_f0(path):
        with wave.open(path) as w: y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768
        f, _ = pw.harvest(y, sr); return float(np.median(f[f > 0]))
    base = med_f0(str(src))
    up = med_f0(vary_voice(str(src), str(tmp_path / "b.wav"), pitch_semitones=12))
    dn = med_f0(vary_voice(str(src), str(tmp_path / "c.wav"), pitch_semitones=-6))
    assert 1.85 < up / base < 2.15 and 0.65 < dn / base < 0.75
