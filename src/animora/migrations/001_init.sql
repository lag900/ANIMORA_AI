CREATE TABLE projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL
);
-- Append-only fact versions. Current value = latest 'approved' version.
CREATE TABLE facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id),
  key TEXT NOT NULL, version INTEGER NOT NULL,
  value_json TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('approved','proposed','rejected')),
  source TEXT NOT NULL, rationale TEXT, created_at TEXT NOT NULL,
  UNIQUE (project_id, key, version)
);
CREATE INDEX facts_lookup ON facts(project_id, key, status);
CREATE TABLE entity_states (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  project_id TEXT NOT NULL REFERENCES projects(id),
  entity TEXT NOT NULL, shot_index INTEGER NOT NULL,
  attr TEXT NOT NULL, value_json TEXT NOT NULL, change_reason TEXT
);
CREATE TABLE characters (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  name TEXT NOT NULL, profile_json TEXT NOT NULL,
  locked INTEGER NOT NULL DEFAULT 0, locked_json TEXT,
  created_at TEXT NOT NULL
);
CREATE TABLE character_refs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  character_id TEXT NOT NULL REFERENCES characters(id),
  view TEXT NOT NULL, path TEXT NOT NULL,
  embedder TEXT NOT NULL, embedding_json TEXT NOT NULL,
  approved INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE productions (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  mode TEXT NOT NULL CHECK (mode IN ('autonomous','supervised','manual')),
  state TEXT NOT NULL, plan_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE tasks (
  id TEXT PRIMARY KEY,
  production_id TEXT NOT NULL REFERENCES productions(id),
  kind TEXT NOT NULL, shot_id TEXT, agent TEXT NOT NULL,
  params_json TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN
    ('pending','awaiting_approval','running','succeeded','failed','blocked','canceled')),
  attempts INTEGER NOT NULL DEFAULT 0,
  input_hash TEXT, output_path TEXT, mocked INTEGER NOT NULL DEFAULT 0,
  quality_json TEXT, error TEXT, updated_at TEXT NOT NULL
);
CREATE TABLE task_deps (
  task_id TEXT NOT NULL REFERENCES tasks(id),
  depends_on TEXT NOT NULL REFERENCES tasks(id),
  PRIMARY KEY (task_id, depends_on)
);
CREATE TABLE decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  production_id TEXT NOT NULL, actor TEXT NOT NULL,
  decision TEXT NOT NULL, rationale TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE task_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id TEXT NOT NULL, attempt INTEGER NOT NULL,
  outcome TEXT NOT NULL, seconds REAL, detail TEXT, created_at TEXT NOT NULL
);
