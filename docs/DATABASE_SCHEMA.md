# Database schema
Source of truth: `src/animora/migrations/001_init.sql` (SQLite now, Postgres in M7). Applied by `animora.db.migrate`, tracked in `schema_migrations`.
projects 1-* facts (append-only versions; current = latest approved) | projects 1-* entity_states (continuity) | projects 1-* characters 1-* character_refs (embedding, approved)
projects 1-* productions 1-* tasks; tasks *-* tasks via task_deps; tasks 1-* task_attempts; productions 1-* decisions (rationale log).
