# ANIMORA AI (Milestone 1: engine core)

Local-first AI animation production engine. **Not a working film generator yet**: no image/video/Blender provider is integrated. See `docs/CAPABILITY_MATRIX.md` for exactly what is validated.

```
pip install -e '.[dev]' && pytest          # CPU tests
python scripts/check_hardware.py            # run these on the GPU machine; each prints measured results or "Unavailable"
python scripts/test_cuda.py && python scripts/benchmark_blender.py && python scripts/test_offline_pipeline.py
```
Docs: ROADMAP, ARCHITECTURE, DATABASE_SCHEMA, DEPENDENCY_GRAPH, CAPABILITY_MATRIX in `docs/`. No external AI APIs, no credentials needed.

## Phase 2 (real local image generation)
See `docs/PHASE2.md` for exact install, run, diagnostics and recovery commands. Quick start: `./setup.sh --download sd15 ip-adapter && ./run_diagnostics.sh && .venv/bin/animora demo --auto-approve`
