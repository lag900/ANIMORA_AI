"""Real storyboard-card + animatic rendering (PIL + FFmpeg). An animatic is timed storyboard stills for review.
It is NOT animation and is labelled as such in outputs."""
from __future__ import annotations
import subprocess, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"):
        if Path(p).exists(): return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def render_storyboard_card(shot, out_png: str, size=(960, 540)) -> str:
    im = Image.new("RGB", size, (24, 26, 33)); d = ImageDraw.Draw(im)
    d.rectangle([20, 20, size[0] - 20, size[1] - 20], outline=(90, 95, 110), width=2)
    d.text((40, 36), f"{shot.id}  |  {shot.camera}  |  {shot.duration_seconds:.1f}s  |  {shot.environment}", fill=(240, 200, 90), font=_font(24))
    d.text((40, 80), "Characters: " + (", ".join(shot.characters) or "-"), fill=(180, 220, 255), font=_font(22))
    y = 130
    for line in textwrap.wrap(shot.description, 60)[:8]:
        d.text((40, y), line, fill=(235, 235, 235), font=_font(24)); y += 34
    if shot.dialogue:
        d.text((40, size[1] - 90), "\u201c" + shot.dialogue[:70] + "\u201d", fill=(160, 255, 170), font=_font(22))
    d.text((size[0] - 330, size[1] - 50), "STORYBOARD / ANIMATIC (not animation)", fill=(150, 150, 150), font=_font(14))
    im.save(out_png); return out_png

def run_ffmpeg(args: list[str]) -> None:
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-500:]}")

def build_animatic(cards: list[tuple[str, float]], out_mp4: str, fps: int = 24) -> str:
    """cards: [(png, seconds)] -> mp4 (libx264; NVENC is used only by the GPU render path)."""
    listfile = Path(out_mp4).with_suffix(".txt")
    lines = []
    for png, sec in cards:
        lines += [f"file '{Path(png).resolve()}'", f"duration {sec}"]
    lines.append(f"file '{Path(cards[-1][0]).resolve()}'")
    listfile.write_text("\n".join(lines))
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listfile), "-vf", f"fps={fps},format=yuv420p", "-c:v", "libx264", out_mp4])
    return out_mp4

def concat_videos(paths: list[str], out_mp4: str) -> str:
    listfile = Path(out_mp4).with_suffix(".concat.txt")
    listfile.write_text("\n".join(f"file '{Path(p).resolve()}'" for p in paths))
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy", out_mp4])
    return out_mp4

def probe_duration(path: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True)
    return float(r.stdout.strip())
