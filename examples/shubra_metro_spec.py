"""Generates spec JSONs for the Shubra street + metro clip (procedural primitives, CPU Cycles)."""
import json, sys
chars = lambda a, b: [
 {"name": "Mimo", "kind": "elephant", "colors": {"body": "#2aa7a0", "accent": "#f2c230"}, "start": a},
 {"name": "Zizo", "kind": "fox", "colors": {"body": "#f28a30", "accent": "#2f6fd6"}, "start": b, "scale": 0.9}]
base = {"fps": 12, "resolution": [704, 396], "engine": "CYCLES", "samples": 12, "denoise": True, "device": "cpu"}
street = {**base, "environment": {"name": "Shubra street", "style": "shubra", "ground": "#4a4a50", "sky": "#f6d9a8", "props": []},
  "characters": chars([-3.0, 1.5, 0], [-1.6, 1.5, 0]),
  "shots": [{"id": "street_a", "frames": 36, "camera": {"preset": "wide", "move": "pan"}, "actions": {"Mimo": "walk", "Zizo": "walk"}},
            {"id": "street_b", "frames": 36, "camera": {"preset": "medium", "move": "dolly_in"}, "actions": {"Mimo": "idle", "Zizo": "wave"}}]}
metro = {**base, "environment": {"name": "Metro platform", "style": "metro", "ground": "#c8c4bc", "sky": "#40444c", "train_frames": 36, "sun": 0.2, "fill": 60, "rim": 100, "props": []},
  "characters": chars([-1.4, 1.8, 0], [0.2, 1.8, 0]),
  "shots": [{"id": "metro_a", "frames": 36, "camera": {"preset": "wide", "move": "dolly_in"}, "actions": {"Mimo": "idle", "Zizo": "jump"}}]}
for n, s in (("street", street), ("metro", metro)):
    s["out_dir"] = f"{sys.argv[1]}/{n}"; json.dump(s, open(f"{sys.argv[1]}/{n}.json", "w"))
