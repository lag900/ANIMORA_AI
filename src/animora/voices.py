"""Voice registry (per-character voice id + consent record) and a CPU voice-variety layer.

Honest scope: the variety layer (WORLD pitch/formant shift) only changes the timbre of an
existing TTS voice. It does NOT make an Egyptian voice and is a fallback, not a quality path.
Engine licence data lives in voice_engines.json and each entry carries its source URL.
"""
from __future__ import annotations
import json, hashlib, datetime as dt
from dataclasses import dataclass, asdict, field
from pathlib import Path

ENGINES = json.loads((Path(__file__).with_name("voice_engines.json")).read_text())["engines"]
CLONING_KINDS = {"zero_shot_clone", "finetuned", "voice_conversion"}


class VoiceError(ValueError):
    pass


@dataclass
class Consent:
    speaker_name: str
    granted_on: str            # ISO date
    scope: list[str]           # e.g. ["animora_project", "commercial_release"]
    commercial: bool
    evidence_path: str         # path to signed consent / release file
    evidence_sha256: str       # hash of that file, checked on validate
    revoked: bool = False

    def validate(self, need_commercial: bool, check_file: bool = True):
        if self.revoked: raise VoiceError("consent revoked")
        if need_commercial and not self.commercial: raise VoiceError("consent does not cover commercial use")
        dt.date.fromisoformat(self.granted_on)
        if check_file:
            p = Path(self.evidence_path)
            if not p.is_file(): raise VoiceError(f"consent evidence missing: {p}")
            if hashlib.sha256(p.read_bytes()).hexdigest() != self.evidence_sha256: raise VoiceError("consent evidence hash mismatch")


@dataclass
class Voice:
    voice_id: str
    engine: str                 # key in voice_engines.json
    model_ref: str              # onnx path / HF id+revision
    language: str
    dialect: str                # honest: "ar-JO", "ar-EG", "en-US"
    persona: str                # "old man", "little girl"...
    variety: dict = field(default_factory=dict)   # {"pitch_semitones":..,"formant_ratio":..}
    consent: Consent | None = None
    notes: str = ""


class VoiceRegistry:
    def __init__(self, path: str | None = None, commercial: bool = True):
        self.path = Path(path) if path else None
        self.commercial = commercial
        self.voices: dict[str, Voice] = {}
        self.assign: dict[str, str] = {}   # character -> voice_id
        if self.path and self.path.exists(): self._load()

    def add(self, v: Voice, check_files: bool = True):
        if v.engine not in ENGINES: raise VoiceError(f"unknown engine {v.engine}")
        e = ENGINES[v.engine]
        if self.commercial and e["commercial"] is not True:
            raise VoiceError(f"engine {v.engine} licence is not verified commercial-OK ({e['licence']})")
        if e["kind"] in CLONING_KINDS:
            if v.consent is None: raise VoiceError("cloning/finetuned voice requires a consent record")
            v.consent.validate(self.commercial, check_files)
        if v.dialect.lower() == "ar-eg" and e.get("egyptian") is not True:
            raise VoiceError(f"engine {v.engine} is not validated for Egyptian Arabic")
        if v.voice_id in self.voices: raise VoiceError("duplicate voice_id")
        self.voices[v.voice_id] = v
        return v

    def assign_character(self, character: str, voice_id: str):
        if voice_id not in self.voices: raise VoiceError("unknown voice_id")
        if character in self.assign: raise VoiceError(f"{character} already has a voice")
        self.assign[character] = voice_id

    def voice_for(self, character: str) -> Voice:
        if character not in self.assign: raise VoiceError(f"no voice assigned to {character}")
        return self.voices[self.assign[character]]

    def revoke(self, voice_id: str):
        v = self.voices[voice_id]
        if v.consent: v.consent.revoked = True

    def save(self):
        self.path.write_text(json.dumps({"voices": {k: asdict(v) for k, v in self.voices.items()}, "assign": self.assign}, ensure_ascii=False, indent=1))

    def _load(self):
        d = json.loads(self.path.read_text())
        for k, v in d["voices"].items():
            c = v.pop("consent"); self.voices[k] = Voice(**v, consent=Consent(**c) if c else None)
        self.assign = d["assign"]


def vary_voice(in_wav: str, out_wav: str, pitch_semitones: float = 0.0, formant_ratio: float = 1.0, rate: float = 1.0) -> str:
    """CPU fallback: WORLD analysis/resynthesis. formant_ratio<1 -> smaller/younger vocal tract, >1 -> larger.
    Changes timbre only; naturalness is limited and must be judged by ear."""
    import numpy as np, pyworld as pw, wave
    with wave.open(in_wav) as w:
        sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768
    f0, t = pw.harvest(x, sr); sp = pw.cheaptrick(x, f0, t, sr); ap = pw.d4c(x, f0, t, sr)
    f0 = f0 * 2 ** (pitch_semitones / 12)
    if formant_ratio != 1.0:   # warp spectral envelope along frequency axis
        n = sp.shape[1]; idx = np.clip(np.arange(n) / formant_ratio, 0, n - 1)
        sp = np.stack([np.interp(idx, np.arange(n), row) for row in sp])
    y = pw.synthesize(f0, sp, ap, sr, 5.0)
    if rate != 1.0:
        y = np.interp(np.arange(0, len(y), rate), np.arange(len(y)), y)
    y = y / max(1e-9, np.abs(y).max()) * 0.9
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((y * 32767).astype(np.int16).tobytes())
    return out_wav


PRESETS = {  # starting points only; tune by ear
    "old_man": dict(pitch_semitones=-3, formant_ratio=1.08, rate=0.92),
    "big_man": dict(pitch_semitones=-5, formant_ratio=1.15),
    "young_girl": dict(pitch_semitones=4, formant_ratio=0.9),
    "little_girl": dict(pitch_semitones=7, formant_ratio=0.8, rate=1.05),
}
