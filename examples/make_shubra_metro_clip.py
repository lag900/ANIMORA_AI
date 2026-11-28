"""Assemble the Shubra + metro clip from rendered frames: video, synthesized SFX/ambience, Arabic subtitles.
No speech (no validated Egyptian voice). Subtitle text was written by the developer, not a native speaker: have it checked.
Usage: python make_shubra_metro_clip.py /tmp/clip /tmp/clip/final.mp4"""
import subprocess, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animora import audio, assemble
W, out = Path(sys.argv[1]), sys.argv[2]; FPS = 12
shots = [("street", "street_a"), ("street", "street_b"), ("metro", "metro_a")]
parts = []
for i, (scene, sid) in enumerate(shots):
    parts.append(assemble.frames_to_video(str(W / scene / sid), FPS, str(W / f"{sid}.mp4")))
(W / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(W / "list.txt"), "-c", "copy", str(W / "silent.mp4")], check=True)
dur = 9.0
audio.ambient_noise(str(W / "amb_street.wav"), 6.4, "street"); audio.ambient_noise(str(W / "amb_metro.wav"), 3.2, "metro")
audio.rumble(str(W / "rumble.wav"), 3.0)
for k in ("footstep", "whoosh", "pop", "chime", "boing"): audio.synth_sfx(k, str(W / f"{k}.wav"))
tracks = [(str(W / "amb_street.wav"), 0.0), (str(W / "amb_metro.wav"), 5.8), (str(W / "rumble.wav"), 6.0), (str(W / "whoosh.wav"), 2.9), (str(W / "chime.wav"), 6.1),
          (str(W / "pop.wav"), 4.2), (str(W / "pop.wav"), 4.9), (str(W / "boing.wav"), 7.2), (str(W / "boing.wav"), 8.0)]
tracks += [(str(W / "footstep.wav"), 0.25 + j * 0.42) for j in range(7)]
audio.mix(tracks, str(W / "mix.wav"), total=dur)
srt = audio.write_srt([(0.4, 2.9, "شبرا... الصبح بدري والشارع صاحي"), (3.3, 5.8, "يالله بينا نلحق المترو!"), (6.3, 8.8, "المترو وصل... اتفضلوا")], str(W / "sub.srt"))
assemble.mux(str(W / "silent.mp4"), str(W / "mix.wav"), srt, out)
print(assemble.probe(out))
