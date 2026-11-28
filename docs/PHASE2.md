# Phase 2: real local image generation (RTX 4050 6 GB target)

**Status: written and CPU-tested only. Nothing here is GPU-validated until `./run_diagnostics.sh` reports it on your machine.**

## Install (Ubuntu)
```
git clone https://github.com/lag900/ANIMORA_AI && cd ANIMORA_AI
./setup.sh                          # venv, driver/CUDA check, matching PyTorch, deps, ComfyUI, storage plan. Downloads no models.
./setup.sh --download sd15 ip-adapter     # ~5.0 GB, asks you to type 'yes'. SDXL (~6.5 GB) is optional: --download sdxl
```
Sizes are computed live from the HuggingFace API (fp16 subsets only): sd15 1.99 GB, sdxl 6.46 GB, ip-adapter 3.05 GB. Downloads refuse to leave less than 15 GB free. External SSD: `ANIMORA_MODELS_DIR=/mnt/ssd/models ./setup.sh`.

## Run
```
.venv/bin/animora demo --auto-approve        # 2 characters x 4 views, environment, 3 storyboard frames -> outputs/demo/ (+ demo_report.json)
.venv/bin/animora demo --model sd15          # force the light model
.venv/bin/animora gen "a cartoon cat" --model sd15 --out outputs/cat.png
```
Every PNG gets a `.png.json` with seed, prompt, model repo+revision+licence, offload mode, OOM attempts, load/generate seconds, peak RSS/VRAM/temp, image and reference hashes, library versions.
`demo_report.json` includes `network_audit`: a socket guard blocks and records any non-loopback connection while generating (the process also runs with HF offline flags).

## Diagnostics
```
./run_diagnostics.sh      # -> reports/diagnostics.json (CPU tests, hardware, CUDA, Blender if installed, image benchmark, offline pipeline)
```
## Recovery
- Setup failed: read `~/animora-data/setup.log`, fix, re-run `./setup.sh` (finished steps are skipped; `--reset` redoes all).
- Interrupted download: re-run the same `--download`; partial files resume. Corrupt file: the sha256 check fails and names the file; delete it and re-run.
- CUDA OOM: the generator unloads, retries with sequential offload, then 75% resolution, then stops (max 3 attempts) and records each attempt. If SDXL fails entirely the demo falls back to SD 1.5 at 512.
- `torch.cuda.is_available()` False: `.venv/bin/python scripts/test_cuda.py`; override wheel index: `TORCH_INDEX=cu124 ./setup.sh --reset`.
- Send me `reports/diagnostics.json` and `outputs/demo/demo_report.json`.

## Honest status of each piece
| Piece | Status |
|---|---|
| Storage plan, existing-file detection, disk floor, consent gate, sha256 verify, licence manifest | CPU-tested (live HF listing used for sizes; integrity logic tested with synthetic files) |
| Licence classification (OpenRAIL++, OpenRAIL-M restricted; Apache ok; unknown blocked) | CPU-tested. Informational, not legal advice: OpenRAIL has use restrictions you must pass on |
| Generator control flow (savers, seeds, metadata, one-model-at-a-time, bounded OOM ladder) | CPU-tested with a real tiny diffusers model (random weights, noise output) and fake pipelines |
| Real SDXL / SD1.5 inference, model CPU offload, sequential offload, fp16, CUDA memory numbers | Implemented, NOT validated |
| IP-Adapter conditioning (single and multi-reference) | Implemented, NOT validated. Multi-reference may need a composite fallback |
| LoRA loading (`GenParams.lora`) | Implemented, NOT validated. LoRA training: not built |
| ComfyUI | Installed by setup.sh and pointed at the model folder. NOT used for generation yet, no adapter |
| Consistency metric | Colour/layout baseline only |
| setup.sh | `bash -n` syntax-checked only. Never executed end to end |
