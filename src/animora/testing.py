"""TEST-ONLY provider. Produces clearly marked placeholder clips so orchestration logic can be tested.
Everything it outputs is flagged mocked=True; pipeline summaries then report 'completed_with_mocks', never 'completed'."""
from __future__ import annotations
from PIL import Image
from .animatic import run_ffmpeg

class MockProvider:
    def __init__(self, fail_qc: dict[str, int] | None = None):
        self.fail_qc = dict(fail_qc or {}); self.shot_calls: dict[str, int] = {}
    def generate_reference(self, spec, out):
        Image.new("RGB", (64, 64), (200, 60, 60)).save(out); return {"path": out, "mocked": True}
    def generate_shot(self, spec, refs, out, attempt=1):
        sid = spec["id"]; self.shot_calls[sid] = self.shot_calls.get(sid, 0) + 1
        run_ffmpeg(["-f", "lavfi", "-i", f"color=c=gray:s=160x90:d={spec['duration_seconds']}:r=12", "-pix_fmt", "yuv420p", out])
        return {"path": out, "mocked": True}
    def evaluate_shot(self, spec, path):
        sid = spec.get("id") or path.split("/")[-1].split(".")[0]
        left = self.fail_qc.get(sid, 0)
        if left > 0:
            self.fail_qc[sid] = left - 1; return {"passed": False, "reason": "forced test failure"}
        return {"passed": True}
