"""Shot assembly with FFmpeg: frames -> mp4, mux audio, subtitles."""
from __future__ import annotations
import json, subprocess

def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-800:])

def frames_to_video(frame_glob_dir: str, fps: int, out: str) -> str:
    _run(["ffmpeg", "-y", "-v", "error", "-framerate", str(fps), "-i", f"{frame_glob_dir}/frame_%04d.png",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", out]); return out

def mux(video: str, audio: str | None, srt: str | None, out: str, burn: bool = True, font: str = "Noto Sans Arabic") -> str:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", video]
    if audio: cmd += ["-i", audio]
    if srt and burn:
        style = f"FontName={font},FontSize=22,Outline=2,Alignment=2"
        cmd += ["-vf", f"subtitles={srt}:force_style='{style}'"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio: cmd += ["-c:a", "aac", "-shortest"]
    cmd += [out]; _run(cmd); return out

def probe(path: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,codec_name",
                        "-of", "json", path], capture_output=True, text=True)
    return json.loads(r.stdout)
