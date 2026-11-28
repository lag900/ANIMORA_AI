# Dependency graphs
Module dependencies:
```mermaid
graph TD
 hardware --> planner; planner --> director; gpu --> pipeline; llm --> director; schemas --> director; director --> pipeline
 memory --> director; characters --> pipeline; animatic --> pipeline; storage --> planner; db --> director; db --> memory; db --> characters; db --> pipeline
```
Production task DAG per shot: `storyboard_card -> shot_render <- (character_ref(s), environment_ref)`; `shot_render -> shot_qc -> assemble`; all cards -> `animatic`.
