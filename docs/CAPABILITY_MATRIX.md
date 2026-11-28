# Capability matrix

Labels: **Implemented** (code exists, not yet validated), **CPU Validated** (automated tests pass on CPU, real behaviour), **GPU Validated** (measured on a real GPU; none yet),
**Hardware Limited** (measured to exceed available hardware), **Experimental**, **Failed**, **Planned** (no code).
A GPU feature is never marked GPU Validated from a CPU run. Sandbox used for validation: 1 vCPU, 2 GB RAM, no GPU, no Blender, no torch.

| Capability | Spec ref | Status | Evidence / caveat |
|---|---|---|---|
| Hardware detection (GPU/VRAM/driver/CUDA/RAM/disk/tools) | 501+ | CPU Validated | tests/test_hardware_planner.py. nvidia-smi parsing tested on a fixture copied from the user's stated specs, not on a real RTX 4050. |
| Adaptive model + quantization selection | 501+ | CPU Validated | Pure logic over `model_catalog.json`; VRAM numbers are estimates until calibrated on a GPU. |
| Safe video resolution/duration/batch | 501+ | CPU Validated (logic) | Heuristic memory model; `estimate: true` in output until calibrated. |
| Multi-GPU placement | 501+ | CPU Validated (logic) | Simulated reports only; never run on 2 GPUs. |
| Alternatives when hardware-limited | 501+ | CPU Validated | Falls back to "use Blender pipeline" when no video model fits. |
| GPU resource manager (sequential load, bounded OOM recovery) | 21-25, 32 | CPU Validated (logic) | Tested with simulated OOM exceptions. Real CUDA OOM handling: `scripts/test_cuda.py` (GPU Validated pending). |
| CPU benchmark | 7 | CPU Validated | Real numpy matmul timing. |
| GPU / LLM / image / video / Blender benchmarks | 7, 15 | Implemented | Scripts exist, exit 2 "Unavailable" without prerequisites. Never run on a GPU yet. |
| Local-only LLM backends (Ollama, llama.cpp server) | 8, 9 | CPU Validated (protocol) | Tested against a local HTTP stub. Never run against a real model. Remote hosts are refused. |
| Schema-validated structured output with bounded repair | 462 | CPU Validated | |
| AI Director: requirements from brief (LLM) | 46-50 | Implemented | Needs a running local LLM; untested with a real model. |
| AI Director: LLM planning | 51-52 | Implemented | Same. |
| AI Director: rule-based planner, estimate, task DAG, decisions, modes, pause/cancel, approvals | 51-70 | CPU Validated | tests/test_pipeline.py, test_llm_director.py. |
| Bounded targeted regeneration, partial-failure preservation, idempotent reruns | 63-65, 464 | CPU Validated | Using a test-only provider whose outputs are flagged mocked. |
| Production memory (versions, approval, rollback, isolation, continuity conflicts) | 326-350 | CPU Validated | Keyword retrieval only. Embedding retrieval and knowledge graph: Planned. |
| Character Studio (IDs, canonical refs, identity lock) | 116-145 | CPU Validated | |
| Identity consistency evaluation | 143-144 | CPU Validated (baseline) | Colour/layout embedding, NOT a face/identity model. Needs CLIP/DINOv2 on GPU to be meaningful for art. |
| Storyboard cards + animatic (PIL + FFmpeg) | 166+, 481 | CPU Validated | Timed stills for review. This is an animatic, not animation. |
| Final assembly (FFmpeg concat) | 365-366 | CPU Validated | Only on clips supplied by a provider. |
| Storage budget, 15 GB disk floor, resumable verified downloads | 44-48 | CPU Validated | Range resume + sha256 tested on a local server. Licence validation: Planned. |
| SQLite schema + migrations | 463 | CPU Validated | Postgres migration: Planned. |
| Model store: size plan, existing-file detection, 15 GB floor, consent, sha256, licence manifest | 44-48, 25 | CPU Validated | docs/PHASE2.md |
| Image generator control flow (seeds, metadata, unload-before-load, OOM ladder, VAE tiling API) | 14-17, 23 | CPU Validated | Real diffusers + tiny random-weight model. Found and fixed a real API bug. |
| SDXL / SD1.5 real inference, offload, fp16 on CUDA | 10-13, 26-28 | Implemented (not validated) | No GPU here |
| IP-Adapter, LoRA loading | 21-22 | Implemented (not validated) | |
| Offline proof (socket guard + HF offline flags) | 47 | CPU Validated | Python-level only |
| Phase 2 demo (2 chars x 4 views, env, 3 frames) | 41-46 | Implemented (not validated) | Fails honestly if models are missing |
| setup.sh / run_diagnostics.sh | 1-10, 26-40 | Implemented (diagnostics CPU run OK; setup.sh syntax only) | |
| ComfyUI install | 14 | Implemented (install only, no generation adapter) | |
| LTX-Video 2B | 15 | Experimental (script only) | Not run. |
| Wan 2.1 1.3B | 16 | Planned | After compatibility testing. |
| Blender scene build, rigging, Eevee/Cycles-OptiX render | 18-20 | Planned | M3. Benchmark script only. |
| NVENC encode | 43 | Planned | Detection implemented, encode path not. |
| Voice (Piper/CosyVoice), Whisper, lip sync, SFX | 291-310 | Planned | M4 |
| Model training studio | 391-410 | Planned | After repeatable production workflows (496). |
| Web UI / dashboard, auth, RBAC | 411-455 | Planned | Deliberately last. |
| Real end-to-end film generation | 476-493 | **Not working** | No generation provider exists yet. The pipeline fails honestly with `ProviderUnavailable`. |

## Phase 3: audio, Blender, assembly (measured in a CPU-only sandbox)

| Feature | Label | Evidence |
|---|---|---|
| Blender 4.2.9 headless scene build (procedural primitive characters, bone-parented armature, props, lights, camera) | CPU-tested | tests/test_audio_blender.py::test_blender_render; non_manifold_total = 0 |
| Cycles CPU render | CPU-tested | ~3.4 s/frame at 640x360, 16 samples, 1 vCPU. Eevee: NOT tested (needs GL/GPU) |
| Characters | Implemented | Procedural primitives (not AI art). Wave/walk/jump/idle keyframes; wave arm fixed after visual check, motion beyond frame 1 only spot-checked |
| Piper TTS (English en_US-lessac-medium) | CPU-tested | Whisper tiny round-trip similarity 1.0 on one sentence |
| Piper TTS Arabic (ar_JO-kareem-medium) | CPU-tested, Jordanian only | Whisper base round-trip similarity 0.968 on one sentence. NOT Egyptian: no validated Egyptian voice exists; Egyptian is unsupported |
| Whisper (faster-whisper, int8 CPU) word timestamps + SRT | CPU-tested | tiny (en), base (ar) |
| Synthesized SFX (whoosh, boing, footstep, chime, pop), ambient pad | CPU-tested | generated by math, no sample libraries |
| FFmpeg mix with sidechain ducking + loudnorm | CPU-tested | output stream checked |
| Subtitle burn-in incl. Arabic | CPU-tested | frame viewed: Arabic joined and right-to-left correct (libass without harfbuzz still rendered correctly for this sentence) |
| End-to-end (scripts/e2e_cpu_av.py) | CPU-tested | 12-frame render -> mp4 + mixed audio + subtitles, ffprobe: h264 + aac, 1.0 s |

Voices are small (~60 MB each) downloads from rhasspy/piper-voices rev 613b6e5ad36ddca4e70e171957291483dc244d9f; tests skip when missing. Only one sentence per language was measured; that is not a quality claim.

## Voices (research + registry)
See docs/VOICES.md. Registry/consent checks and the pyworld pitch/formant layer are CPU-tested (tests/test_voices.py). No Egyptian voice is validated; no cloning engine was run.

## Shubra + metro clip (examples/)
9 s, 12 fps, 704x396, Cycles CPU (12 samples + denoise), ~8-14 s/frame on 1 vCPU, 108 frames (~17 min total). Procedural primitives, not AI art, not Disney quality. No speech. SFX/ambience are synthesized. Arabic subtitles written by the developer (not native-checked). CPU-tested. Egyptian voice scripts (scripts/get_egyptian_voice.py, scripts/test_egyptian_voices.py): Implemented, NOT run (GPU/Egyptian quality unvalidated).

## Local image-to-video (LTX-Video 2B distilled 0.9.8): GPU-UNVALIDATED
src/animora/videogen.py, scripts/get_ltx_i2v.py (download ~16.7 GB, consent + 15 GB floor + sha256), scripts/run_i2v_ltx.py (one command, logs peak VRAM and seconds). CPU-tested: frame math, image fitting, and the pipeline wiring with tiny random weights. NOT tested: loading the real 0.9.8 single file (transformer/VAE from_single_file), 6 GB VRAM fit, speed, quality. Wan 2.2 TI2V-5B: not built (see report).
