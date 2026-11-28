# Roadmap (dependency order)

Target dev machine: HP Victus 16, RTX 4050 Laptop 6 GB, 16 GB RAM, 50 GB disk. Everything is hardware-adaptive; nothing is tied to this GPU.

## M1 (this repo): engine core. Acceptance: `pytest` green, `scripts/*` report measured values or "Unavailable".
Hardware intelligence, GPU manager, local LLM backends, Director + task DAG + orchestrator, production memory, character studio, animatic, storage.
## M2: local visual generation. Acceptance: on the 4050, `benchmark_image.py` GPU Validated; a ComfyUI adapter produces character reference sheets for 2 characters that pass `CharacterStudio.evaluate` with a learned embedder (CLIP/DINOv2).
Needs: ComfyUI install, SDXL low-mem + SD1.5 weights (user downloads), llama.cpp + Qwen3-4B Q4_K_M, real Director run.
## M3: Blender animation engine (primary). Acceptance: scripted Blender scene, 2 rigged characters, 3 shots, Eevee preview + Cycles OptiX final render on the GPU, editable .blend kept.
## M4: audio. Piper TTS (Egyptian Arabic quality must be evaluated, not assumed), Whisper alignment, SFX, mix.
## M5: the 30 s short, end to end, with measured times/VRAM, QC report, one targeted shot regeneration demo.
## M6: experimental video (LTX 2B at 512x320, ~2 s) behind a flag; Wan 1.3B after compatibility tests.
## M7: API (FastAPI) + Postgres + UI. Dashboard last.
## M8: LoRA training, 5-minute episode, multi-episode continuity.
