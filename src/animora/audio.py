"""Local audio: Piper TTS, synthesized SFX, Whisper subtitles, ffmpeg mixing.
Labels: CPU-tested where tests exist (tests/test_audio.py). No external APIs."""
from __future__ import annotations
import difflib, math, re, struct, subprocess, wave
from pathlib import Path

SR = 22050


def piper_tts(text: str, voice_onnx: str, out_wav: str) -> float:
    """Synthesize speech with a local Piper voice. Returns duration in seconds."""
    from piper import PiperVoice
    voice = PiperVoice.load(voice_onnx)
    with wave.open(out_wav, "wb") as w:
        voice.synthesize_wav(text, w)
    return wav_duration(out_wav)


def wav_duration(p: str) -> float:
    with wave.open(p) as w:
        return w.getnframes() / w.getframerate()


def _write(path: str, samples) -> str:
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", max(-32767, min(32767, int(s * 32767)))) for s in samples))
    return path


def synth_sfx(kind: str, path: str) -> str:
    """Original synthesized SFX (pure math, no sample libraries)."""
    import random
    rnd = random.Random(7)
    def env(i, n, a=0.02, r=0.5):
        t = i / n
        return min(1, t / a) * (1 - t) ** (r * 4)
    if kind == "whoosh":
        n = int(SR * 0.6); lp = 0.0; out = []
        for i in range(n):
            k = 0.02 + 0.3 * math.sin(math.pi * i / n)
            lp += k * (rnd.uniform(-1, 1) - lp); out.append(lp * 3 * math.sin(math.pi * i / n))
    elif kind == "boing":
        n = int(SR * 0.5); ph = 0.0; out = []
        for i in range(n):
            f = 250 + 150 * math.sin(i / SR * 40) * (1 - i / n); ph += 2 * math.pi * f / SR
            out.append(0.6 * math.sin(ph) * env(i, n))
    elif kind == "footstep":
        n = int(SR * 0.15); out = [(rnd.uniform(-1, 1) * 0.4 + math.sin(i / SR * 2 * math.pi * 90) * 0.6) * env(i, n, 0.005, 0.6) for i in range(n)]
    elif kind == "chime":
        n = int(SR * 0.9); out = [0.4 * (math.sin(2 * math.pi * 880 * i / SR) + 0.5 * math.sin(2 * math.pi * 1320 * i / SR)) * env(i, n, 0.005, 0.5) for i in range(n)]
    elif kind == "pop":
        n = int(SR * 0.12); out = [0.8 * math.sin(2 * math.pi * (600 - 3000 * i / SR) * i / SR) * env(i, n, 0.002, 0.7) for i in range(n)]
    else:
        raise ValueError(f"unknown sfx {kind}")
    return _write(path, out)


def ambient_pad(path: str, seconds: float) -> str:
    n = int(SR * seconds); notes = (220.0, 277.18, 329.63)
    out = [0.08 * sum(math.sin(2 * math.pi * f * i / SR + k) for k, f in enumerate(notes)) / 3 * min(1, i / SR) * min(1, (n - i) / SR) for i in range(n)]
    return _write(path, out)


def transcribe(wav: str, model: str = "tiny", language: str | None = None) -> list[dict]:
    """faster-whisper on CPU (int8). Returns segments with word timestamps."""
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = m.transcribe(wav, language=language, word_timestamps=True)
    return [{"start": s.start, "end": s.end, "text": s.text.strip(),
             "words": [{"w": w.word, "start": w.start, "end": w.end} for w in (s.words or [])]} for s in segs]


def _norm(t: str) -> str:
    return re.sub(r"[^\w\s]", "", t.lower()).strip()


def similarity(a: str, b: str) -> float:
    """Intelligibility proxy: ASR transcript vs. source text, 0..1."""
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _ts(t: float) -> str:
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return f"{int(h):02}:{int(m):02}:{int(s):02},{int(round((s % 1) * 1000)):03}"


def write_srt(cues: list[tuple[float, float, str]], path: str) -> str:
    Path(path).write_text("".join(f"{i}\n{_ts(a)} --> {_ts(b)}\n{t}\n\n" for i, (a, b, t) in enumerate(cues, 1)), encoding="utf-8")
    return path


def mix(tracks: list[tuple[str, float]], out: str, voice: str | None = None, duck: bool = True, total: float | None = None) -> str:
    """Mix wavs placed at start offsets (s). If voice is set, other tracks are sidechain-ducked under it."""
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for p, _ in tracks: cmd += ["-i", p]
    if voice: cmd += ["-i", voice]
    parts, labels = [], []
    for i, (_, off) in enumerate(tracks):
        d = int(off * 1000); parts.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=stereo,adelay={d}|{d}[t{i}]"); labels.append(f"[t{i}]")
    bed = "[bed]"
    parts.append("".join(labels) + f"amix=inputs={len(labels)}:normalize=0{bed}")
    if voice:
        vi = len(tracks)
        parts.append(f"[{vi}:a]aresample=44100,aformat=channel_layouts=stereo,asplit=2[v1][v2]")
        if duck:
            parts.append("[bed][v1]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300[ducked]")
        else:
            parts.append("[bed]anull[ducked]; [v1]anullsink")
        parts.append("[ducked][v2]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5[out]")
    else:
        parts.append("[bed]loudnorm=I=-16:TP=-1.5[out]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[out]"]
    if total: cmd += ["-t", str(total)]
    cmd += [out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-800:])
    return out


def ambient_noise(path: str, seconds: float, kind: str = "street") -> str:
    """Original synthesized ambience: filtered noise (street = traffic-ish rumble + slow swell, metro = hum + hiss)."""
    import random
    rnd = random.Random(3); n = int(SR * seconds); lp = 0.0; out = []
    k = 0.03 if kind == "street" else 0.015
    for i in range(n):
        lp += k * (rnd.uniform(-1, 1) - lp)
        swell = 0.6 + 0.4 * math.sin(2 * math.pi * 0.35 * i / SR)
        hum = 0.05 * math.sin(2 * math.pi * 100 * i / SR) if kind == "metro" else 0.0
        out.append((lp * 2.0 * swell + hum) * min(1, i / SR) * min(1, (n - i) / SR))
    return _write(path, out)


def rumble(path: str, seconds: float) -> str:
    """Train-arrival rumble: low noise swell + falling brake squeal."""
    import random
    rnd = random.Random(5); n = int(SR * seconds); lp = 0.0; out = []
    for i in range(n):
        t = i / n; lp += 0.02 * (rnd.uniform(-1, 1) - lp)
        sq = 0.05 * math.sin(2 * math.pi * (1800 - 900 * t) * i / SR) * (t > 0.6) * (1 - t)
        out.append((lp * 4 * math.sin(math.pi * t) ** 0.7 + sq))
    return _write(path, out)
