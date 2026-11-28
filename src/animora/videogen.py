"""Local image-to-video (LTX-Video 2B distilled) helpers. GPU-UNVALIDATED: the wiring is CPU-tested with a tiny
random-weight pipeline only; real VRAM, speed and quality on an RTX 4050 are unmeasured until the user runs scripts/run_i2v_ltx.py.
No external APIs: everything runs from local weights."""
from __future__ import annotations
import contextlib, json, subprocess, time
from pathlib import Path

DISTILLED_TIMESTEPS = [1000, 993, 987, 981, 975, 909, 725, 0.03]   # from the diffusers LTX docs for distilled variants
SCHEDULER_CFG = dict(base_image_seq_len=256, base_shift=0.5, invert_sigmas=False, max_image_seq_len=4096, max_shift=1.15, num_train_timesteps=1000,
                     shift=1.0, shift_terminal=None, stochastic_sampling=False, time_shift_type="exponential", use_beta_sigmas=False,
                     use_dynamic_shifting=False, use_exponential_sigmas=False, use_karras_sigmas=False)   # copied from Lightricks/LTX-Video-0.9.8-13B-distilled scheduler_config.json


def frames_for(seconds: float, fps: int) -> int:
    """LTX needs 8k+1 frames."""
    k = max(1, round(seconds * fps / 8)); return 8 * k + 1


def snap32(v: int) -> int:
    return max(32, int(round(v / 32)) * 32)


def pick_image(path: str) -> Path:
    p = Path(path)
    if p.is_file(): return p
    imgs = sorted(x for x in p.glob("*") if x.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not imgs: raise FileNotFoundError(f"no image in {p}; drop a start frame (png/jpg/webp) there")
    return imgs[0]


def fit_image(img, w: int, h: int):
    """Center-crop to the target aspect, then resize (PIL)."""
    from PIL import Image
    img = img.convert("RGB"); iw, ih = img.size; tr = w / h
    if iw / ih > tr: nw = int(ih * tr); img = img.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
    else: nh = int(iw / tr); img = img.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
    return img.resize((w, h), Image.LANCZOS)


def encode_prompts(text_encoder, tokenizer, prompt: str, negative: str, device="cpu"):
    """Stage 1: T5 runs on CPU (it is ~9.5 GB bf16, too large for 6 GB VRAM), then is freed by the caller."""
    from diffusers import LTXConditionPipeline, FlowMatchEulerDiscreteScheduler
    p = LTXConditionPipeline(scheduler=FlowMatchEulerDiscreteScheduler(**SCHEDULER_CFG), vae=None, text_encoder=text_encoder, tokenizer=tokenizer, transformer=None)
    pe, pm, ne, nm = p.encode_prompt(prompt, negative, do_classifier_free_guidance=False, device=device)
    return pe.cpu(), pm.cpu()


def run_pipeline(pipe, image, prompt_embeds, prompt_mask, width: int, height: int, num_frames: int, fps: int, seed: int = 0, timesteps=None,
                 decode_timestep: float = 0.05, decode_noise_scale: float = 0.025, device: str = "cpu"):
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = pipe(image=fit_image(image, width, height), frame_index=0, strength=1.0, prompt_embeds=prompt_embeds, prompt_attention_mask=prompt_mask,
               width=width, height=height, num_frames=num_frames, frame_rate=fps, guidance_scale=1.0,
               timesteps=timesteps or DISTILLED_TIMESTEPS, image_cond_noise_scale=0.0 if decode_noise_scale is None else 0.15,
               decode_timestep=decode_timestep, decode_noise_scale=decode_noise_scale, generator=g, output_type="pil")
    return out.frames[0]


def frames_to_mp4(frames, out_mp4: str, fps: int, work_dir: str) -> str:
    d = Path(work_dir); d.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames, 1): f.save(d / f"frame_{i:04d}.png")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(fps), "-i", str(d / "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-500:])
    return out_mp4


class Metrics:
    """Wall-clock + peak CUDA memory per stage; honest log written as JSON."""
    def __init__(self): self.rows = []; self.cuda = False

    @contextlib.contextmanager
    def stage(self, name):
        import torch
        self.cuda = torch.cuda.is_available()
        if self.cuda: torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try: yield
        finally:
            self.rows.append({"stage": name, "seconds": round(time.time() - t, 1),
                              "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None})

    def save(self, path, extra=None): Path(path).write_text(json.dumps({"cuda": self.cuda, "stages": self.rows, **(extra or {})}, indent=1))
