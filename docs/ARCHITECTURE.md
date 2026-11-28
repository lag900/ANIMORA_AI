# Architecture

```
brief --> Director --(local LLM via llama.cpp/Ollama, schema-validated)--> ProductionRequirements --> ProductionPlan
                                                                         (validated: ids, refs, duration)
Director.compile --> productions + tasks + task_deps (SQLite) --> Orchestrator
Orchestrator: topological execution, checkpoint in DB, input_hash idempotence, approval checkpoints (supervised),
              QC gate -> bounded targeted regeneration, failure isolation (dependents blocked, siblings continue)
Handlers:   storyboard_card, animatic (real: PIL+FFmpeg) | character_ref, environment_ref, shot_render (Provider) | shot_qc | assemble
Provider:   interface of 3 methods. Default UnavailableProvider fails honestly. ComfyUI / Blender providers come in M2/M3.
Cross-cutting: ProductionMemory (facts, continuity), CharacterStudio (identity), HardwareReport + planner (adaptation),
               GPUResourceManager (one large model at a time, bounded OOM recovery), storage (disk floor, resumable downloads)
```
Rules enforced in code: AI cannot overwrite approved facts; identity fields locked after approval; remote LLM endpoints refused; downloads need explicit consent; any mocked output forces summary state `completed_with_mocks`.
Packages: `src/animora/{hardware,planner,gpu,llm,schemas,director,pipeline,memory,characters,animatic,storage,db}.py`, `model_catalog.json` (data, editable), `migrations/`.
