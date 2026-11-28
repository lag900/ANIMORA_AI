#!/usr/bin/env python3
"""Detect hardware and print the adaptive plan. Measured values only."""
import sys; sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from _common import finish
from animora import hardware, planner, storage
rep = hardware.detect()
plan = planner.plan_placement(rep, ["llm", "image", "video", "tts", "stt"])
data = {"hardware": rep.to_dict(), "cpu_benchmark": planner.cpu_benchmark(),
        "plan": {k: (v.__dict__ if v else None) for k, v in plan["assignments"].items()},
        "video_settings": (planner.safe_video_settings(max(g.vram_free_mb for g in rep.gpus), "vid-ltx-video-2b", fps=24, want_seconds=2) if rep.gpus else None),
        "disk_floor_ok": rep.disk_free_gb >= storage.DISK_FLOOR_GB, "notes": rep.notes}
finish("check_hardware", "GPU Validated" if rep.gpus else "CPU Validated", data)
