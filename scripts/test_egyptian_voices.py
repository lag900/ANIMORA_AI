#!/usr/bin/env python3
"""Generate Egyptian-Arabic sample lines for each preset voice and write a listening report. RUN ON YOUR GPU MACHINE.
Needs: pip install chatterbox-tts==0.1.7 (and a CUDA torch), plus scripts/get_egyptian_voice.py done.
Writes <out>/<persona>_<n>.wav, a Whisper round-trip similarity per line, and report.md for YOU to judge by ear.
Personas use the pyworld variety layer on one base voice (timbre only) unless you pass --ref persona=file.wav
(a recording of a consenting speaker; add a consent record in the voice registry before any real use).
Nothing here is validated until you listen: GPU/Egyptian quality is UNTESTED by the developer."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animora import audio
from animora.voices import PRESETS, vary_voice

LINES = ["انا سبت الشغل و راجع دلوقتي علي طول.", "ازيك يا صاحبي، عامل ايه النهاردة؟", "يلا بينا نلحق المترو قبل ما يفوتنا.", "ده شارع شبرا اللي بحبه، فيه ريحة الحلويات."]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", default="models/egyptian_chatterbox"); ap.add_argument("--out", default="out/voice_test")
    ap.add_argument("--ref", action="append", default=[], help="persona=reference.wav (consented recording)"); ap.add_argument("--whisper", default="small")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import torch, torchaudio as ta
    from safetensors.torch import load_file
    from chatterbox import mtl_tts
    dev = "cuda" if torch.cuda.is_available() else "cpu"; md = Path(a.model_dir)
    m = mtl_tts.ChatterboxMultilingualTTS.from_local(md, dev)  # base weights from the dir
    m.t3.load_state_dict(load_file(md / "t3_mtl23ls_v2.safetensors", device=dev)); m.t3.to(dev).eval()
    refs = dict(r.split("=", 1) for r in a.ref); rows = []
    base = {}
    for i, line in enumerate(LINES):
        t0 = time.time(); wav = m.generate(line, language_id="ar"); p = out / f"base_{i}.wav"; ta.save(str(p), wav.cpu(), m.sr); base[i] = p
        txt = " ".join(s["text"] for s in audio.transcribe(str(p), a.whisper, "ar"))
        rows.append(("base", i, line, txt, audio.similarity(txt, line), time.time() - t0, p.name))
    for persona, kw in PRESETS.items():
        for i, line in enumerate(LINES):
            if persona in refs:
                wav = m.generate(line, language_id="ar", audio_prompt_path=refs[persona]); p = out / f"{persona}_{i}.wav"; ta.save(str(p), wav.cpu(), m.sr)
            else:
                p = out / f"{persona}_{i}.wav"; vary_voice(str(base[i]), str(p), **kw)
            txt = " ".join(s["text"] for s in audio.transcribe(str(p), a.whisper, "ar"))
            rows.append((persona + ("(ref)" if persona in refs else "(pyworld)"), i, line, txt, audio.similarity(txt, line), 0, p.name))
    md_ = ["# Egyptian voice test report", f"device: {dev}; whisper: {a.whisper}", "Similarity is a Whisper round-trip intelligibility proxy, NOT a quality or dialect score. Judge by ear.", "",
           "| voice | line | whisper heard | sim | file |", "|---|---|---|---|---|"]
    md_ += [f"| {r[0]} | {r[2]} | {r[3]} | {r[4]:.2f} | {r[6]} |" for r in rows]
    (out / "report.md").write_text("\n".join(md_), encoding="utf-8"); print("wrote", out / "report.md")

if __name__ == "__main__": main()
