"""Local image generation (diffusers): SDXL + SD1.5 fallback, low-VRAM, IP-Adapter, LoRA, full metadata.
All heavy imports are lazy. GPU code paths are UNVALIDATED until scripts/run_diagnostics.sh passes on a real GPU."""
from __future__ import annotations
import gc, hashlib, json, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
import psutil
from . import licensing, modelstore
from .gpu import GPUResourceManager, is_oom
from .monitor import ResourceMonitor

class GenerationFailed(Exception):
    def __init__(self, msg, attempts): super().__init__(msg); self.attempts = attempts

VIEWS = {
    "front": "front view, facing the camera, full body, standing straight",
    "three_quarter": "three-quarter view, full body, standing",
    "side": "side view, profile, full body, standing",
    "back": "back view, seen from behind, full body, standing",
}
STYLE_SUFFIX = "original cartoon character design, character reference sheet, flat colors, clean outlines, plain white background"
NEGATIVE = "photo, realistic, blurry, text, watermark, extra limbs, deformed, cropped, multiple characters"

def view_prompt(description: str, view: str) -> str:
    return f"{description}, {VIEWS[view]}, {STYLE_SUFFIX}"

@dataclass
class GenParams:
    prompt: str
    negative: str = NEGATIVE
    width: int = 768
    height: int = 768
    steps: int = 25
    guidance: float = 6.5
    seed: int = 0
    model: str = "sdxl"
    ip_images: list[str] = field(default_factory=list)
    ip_scale: float = 0.6
    lora: str | None = None
    lora_scale: float = 0.8

def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _round8(x: float) -> int: return max(256, int(x) // 8 * 8)

class ImageGenerator:
    def __init__(self, models_dir: str | None = None, loader=None, offline_check: bool = True):
        """`loader(model_key, with_ip, dtype) -> pipeline` may be injected (tests use a tiny model). Default loader uses the model store."""
        self.models_dir = models_dir or modelstore.default_models_dir()
        self.registry = modelstore.load_registry()
        self._loader = loader or self._default_loader
        try:
            import torch
            self.torch = torch; self.cuda = torch.cuda.is_available()
        except ImportError:
            self.torch = None; self.cuda = False
        total = (self.torch.cuda.mem_get_info()[1] // 2**20) if self.cuda else 10**9
        self.gpu = GPUResourceManager(total, reserve_mb=800)
        self.pipe = None; self.pipe_key = None; self.offload_mode = None

    # ---- loading ----
    def available_models(self) -> list[str]:
        return [k for k in ("sdxl", "sd15") if Path(modelstore.model_dir(self.models_dir, k), "ANIMORA_MANIFEST.json").exists()]

    def _default_loader(self, key, with_ip, dtype):
        import diffusers
        spec = self.registry[key]; path = modelstore.model_dir(self.models_dir, key)
        man = licensing.read_manifest(path)
        if not man or not man.get("verified"): raise FileNotFoundError(f"{key} not installed/verified at {path}; run: animora models download {key}")
        licensing.assert_commercial_ok(spec["license"])
        Pipe = diffusers.StableDiffusionXLPipeline if spec["pipeline"] == "sdxl" else diffusers.StableDiffusionPipeline
        kw = dict(torch_dtype=dtype, local_files_only=True, use_safetensors=True, variant="fp16")
        if spec["pipeline"] == "sd15": kw.update(safety_checker=None, requires_safety_checker=False)
        ipd = modelstore.model_dir(self.models_dir, "ip-adapter")
        if with_ip:
            from transformers import CLIPVisionModelWithProjection
            kw["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(ipd, subfolder="models/image_encoder", torch_dtype=dtype, local_files_only=True)
        pipe = Pipe.from_pretrained(path, **kw)
        if with_ip:
            sub, w = ("sdxl_models", "ip-adapter_sdxl_vit-h.safetensors") if spec["pipeline"] == "sdxl" else ("models", "ip-adapter_sd15.safetensors")
            pipe.load_ip_adapter(ipd, subfolder=sub, weight_name=w, image_encoder_folder=None)
        return pipe

    def unload(self):
        self.gpu.unload_all(); self.pipe = None; self.pipe_key = None
        gc.collect()
        if self.cuda: self.torch.cuda.empty_cache()

    def _apply_savers(self, pipe, offload: str) -> dict:
        notes = {}
        for fn, vfn in (("enable_vae_tiling", "enable_tiling"), ("enable_vae_slicing", "enable_slicing")):
            for target, name in ((getattr(pipe, "vae", None), vfn), (pipe, fn)):  # newer diffusers: vae.enable_*, older: pipe.enable_vae_*
                if target is not None and hasattr(target, name):
                    try: getattr(target, name)(); notes[fn] = True; break
                    except Exception as e: notes[fn] = f"unsupported: {type(e).__name__}"
            else: notes.setdefault(fn, "unsupported")
        if offload == "sequential":
            try: pipe.enable_attention_slicing(); notes["attention_slicing"] = True
            except Exception: pass
        proc = next(iter(getattr(getattr(pipe, "unet", None), "attn_processors", {}).values()), None)
        notes["attention_processor"] = type(proc).__name__ if proc else "unknown"  # torch SDPA = memory-efficient attention
        if self.cuda:
            if offload == "model": pipe.enable_model_cpu_offload()
            elif offload == "sequential": pipe.enable_sequential_cpu_offload()
            else: pipe.to("cuda")
        else: pipe.to("cpu")
        avail = psutil.virtual_memory().available / 2**20
        if self.cuda and offload != "none" and avail < 3000:
            notes["ram_warning"] = f"only {avail:.0f} MB RAM available; CPU offload may swap"
        return notes

    def _ensure(self, key, with_ip, offload):
        if self.pipe is not None and self.pipe_key == (key, with_ip, offload): return 0.0, {}
        self.unload()  # one large model at a time
        dtype = self.torch.float16 if self.cuda else self.torch.float32
        t = time.perf_counter(); notes = {}
        def load():
            p = self._loader(key, with_ip, dtype); notes.update(self._apply_savers(p, offload)); return p
        self.pipe = self.gpu.acquire(f"{key}|ip={with_ip}", int(self.registry[key].get("min_vram_mb", 0)) if self.cuda else 0, load)
        self.pipe_key = (key, with_ip, offload); self.offload_mode = offload
        return time.perf_counter() - t, notes

    # ---- generation ----
    def _ip_input(self, images):
        from PIL import Image
        ims = [Image.open(p).convert("RGB") for p in images]
        return ims[0] if len(ims) == 1 else ims

    def generate(self, p: GenParams, out_path: str) -> dict:
        """Generate one image with a bounded OOM-recovery ladder. Always writes <out>.json metadata (also on failure)."""
        torch = self.torch
        ladder = ([("model", 1.0), ("sequential", 1.0), ("sequential", 0.75)] if self.cuda else [("none", 1.0)])
        attempts, meta = [], {"params": asdict(p), "device": "cuda" if self.cuda else "cpu"}
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        for offload, scale in ladder:
            w, h = _round8(p.width * scale), _round8(p.height * scale)
            att = {"offload": offload, "width": w, "height": h}
            try:
                with ResourceMonitor() as mon:
                    load_s, notes = self._ensure(p.model, bool(p.ip_images), offload)
                    t = time.perf_counter()
                    if p.lora: self.pipe.load_lora_weights(p.lora)
                    kw = dict(prompt=p.prompt, negative_prompt=p.negative, num_inference_steps=p.steps, guidance_scale=p.guidance, width=w, height=h,
                              generator=torch.Generator("cuda" if self.cuda else "cpu").manual_seed(p.seed))
                    if p.lora: kw["cross_attention_kwargs"] = {"scale": p.lora_scale}
                    if p.ip_images:
                        self.pipe.set_ip_adapter_scale(p.ip_scale); kw["ip_adapter_image"] = self._ip_input(p.ip_images)
                    img = self.pipe(**kw).images[0]
                    if p.lora: self.pipe.unload_lora_weights()
                    gen_s = time.perf_counter() - t
                img.save(out_path)
                att.update(ok=True); attempts.append(att)
                meta.update(ok=True, attempts=attempts, load_seconds=round(load_s, 2), generate_seconds=round(gen_s, 2), resources=mon.result(),
                            memory_savers=notes, offload=offload, output=out_path, image_sha256=_sha(out_path), actual_size=[w, h],
                            ip_image_sha256=[_sha(i) for i in p.ip_images], lora_sha256=_sha(p.lora) if p.lora else None,
                            model=self._model_info(p.model), versions=self._versions(), finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                            validated_on_gpu=self.cuda)
                Path(out_path + ".json").write_text(json.dumps(meta, indent=2)); return meta
            except Exception as e:
                att.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}", oom=is_oom(e)); attempts.append(att)
                self.unload()
                if not is_oom(e): break  # only OOM triggers the degrade ladder; anything else is a real failure
        meta.update(ok=False, attempts=attempts)
        Path(out_path + ".json").write_text(json.dumps(meta, indent=2))
        raise GenerationFailed(f"generation failed after {len(attempts)} attempt(s): {attempts[-1].get('error')}", attempts)

    def generate_with_fallback(self, p: GenParams, out_path: str, fallback: str = "sd15") -> dict:
        try: return self.generate(p, out_path)
        except GenerationFailed as first:
            if p.model == fallback: raise
            q = GenParams(**{**asdict(p), "model": fallback, "width": 512, "height": 512})
            m = self.generate(q, out_path); m["fell_back_from"] = {"model": p.model, "attempts": first.attempts}
            Path(out_path + ".json").write_text(json.dumps(m, indent=2)); return m

    def _model_info(self, key):
        s = self.registry.get(key, {}); return {"key": key, "repo": s.get("repo"), "revision": s.get("revision"), "license": licensing.classify(s.get("license"))}

    def _versions(self):
        v = {"torch": self.torch.__version__ if self.torch else None}
        try:
            import diffusers, transformers; v.update(diffusers=diffusers.__version__, transformers=transformers.__version__)
        except ImportError: pass
        if self.cuda: v["cuda"] = self.torch.version.cuda; v["gpu"] = self.torch.cuda.get_device_name(0)
        return v
