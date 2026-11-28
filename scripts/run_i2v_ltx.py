#!/usr/bin/env python3
"""One-command image-to-video test: LTX-Video 2B distilled, 480p, 2 s. RUN ON YOUR GPU MACHINE (RTX 4050 6 GB target).
GPU-UNVALIDATED by the developer: the wiring was tested on CPU with tiny random weights only. This script logs the real
peak VRAM and seconds per stage to out/i2v/metrics.json so we learn what the card actually does.
Start frame: a file, or a folder (first image; drop a frame from your Flow shot or a Blender render there).
Needs: pip install torch (CUDA) diffusers transformers accelerate sentencepiece protobuf pillow; ffmpeg on PATH."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from animora import videogen as vg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="inputs/start_frames"); ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="worst quality, blurry, jittery, distorted, deformed, watermark")
    ap.add_argument("--model-dir", default="models/ltx_i2v"); ap.add_argument("--out", default="out/i2v")
    ap.add_argument("--seconds", type=float, default=2.0); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--width", type=int, default=704); ap.add_argument("--height", type=int, default=480, help="portrait 9:16: --width 480 --height 704")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--offload", choices=["model", "sequential"], default="model", help="use sequential if you hit CUDA OOM (slower)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    w, h, n = vg.snap32(a.width), vg.snap32(a.height), vg.frames_for(a.seconds, a.fps)
    img_path = vg.pick_image(a.image); md = Path(a.model_dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f"image={img_path} size={w}x{h} frames={n} fps={a.fps} (~{n/a.fps:.1f}s) offload={a.offload}")
    if a.dry_run: return
    import torch
    from PIL import Image
    from transformers import T5EncoderModel, T5Tokenizer
    from diffusers import LTXConditionPipeline, LTXVideoTransformer3DModel, AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler
    if not torch.cuda.is_available(): sys.exit("No CUDA GPU found. This test is meant for the RTX 4050.")
    M = vg.Metrics(); bf = torch.bfloat16
    with M.stage("1_text_encode_cpu"):
        tok = T5Tokenizer.from_pretrained(md); te = T5EncoderModel.from_pretrained(md, torch_dtype=bf, low_cpu_mem_usage=True)
        emb, mask = vg.encode_prompts(te, tok, a.prompt, a.negative, device="cpu"); del te, tok
    ck = str(md / "ltxv-2b-0.9.8-distilled.safetensors")
    with M.stage("2_load_transformer_vae"):
        tr = LTXVideoTransformer3DModel.from_single_file(ck, torch_dtype=bf); vae = AutoencoderKLLTXVideo.from_single_file(ck, torch_dtype=bf)
        pipe = LTXConditionPipeline(scheduler=FlowMatchEulerDiscreteScheduler(**vg.SCHEDULER_CFG), vae=vae, text_encoder=None, tokenizer=None, transformer=tr)
        vae.enable_tiling()
        pipe.enable_model_cpu_offload() if a.offload == "model" else pipe.enable_sequential_cpu_offload()
    with M.stage("3_generate"):
        frames = vg.run_pipeline(pipe, Image.open(img_path), emb.to(bf), mask, w, h, n, a.fps, seed=a.seed)
    mp4 = vg.frames_to_mp4(frames, str(out / f"i2v_{int(time.time())}.mp4"), a.fps, str(out / "frames"))
    M.save(out / "metrics.json", {"image": str(img_path), "size": [w, h], "frames": n, "fps": a.fps, "offload": a.offload, "gpu": torch.cuda.get_device_name(0), "output": mp4})
    print("stages:", M.rows, "\noutput:", mp4, "\nSend me out/i2v/metrics.json and judge the clip by eye.")

if __name__ == "__main__": main()
