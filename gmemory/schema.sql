-- G-Memory canonical schema (Tier 1 traces, Tier 2 query graph, Tier 3 insights).
-- Idempotent: every statement is CREATE ... IF NOT EXISTS. Legacy memory/-schema
-- databases are rebuilt by gmemory/migrate.py (scripts/migrate_memory_db.py).

PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 30000;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- Tier 2 — Query graph
CREATE TABLE IF NOT EXISTS queries (
    id              TEXT PRIMARY KEY,
    query_text      TEXT NOT NULL,
    status          TEXT NOT NULL CHECK(status IN ('resolved','failed','partial')),
    created_at      REAL NOT NULL,
    access_count    INTEGER NOT NULL DEFAULT 0,
    last_accessed   REAL NOT NULL,
    n_agents        INTEGER NOT NULL DEFAULT 0,
    n_rounds        INTEGER NOT NULL DEFAULT 0,
    cost_usd        REAL,                     -- NULL = not reported (never 0)
    wall_clock_s    REAL    NOT NULL DEFAULT 0.0,
    quality_score   REAL,
    tags_json       TEXT NOT NULL DEFAULT '[]',
    embedding       BLOB                      -- raw f32 LE; NULL when no embedder was present
);

CREATE TABLE IF NOT EXISTS query_edges (
    source_id   TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    target_id   TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    similarity  REAL NOT NULL CHECK(similarity BETWEEN 0 AND 1),
    created_at  REAL NOT NULL,
    PRIMARY KEY (source_id, target_id),
    CHECK (source_id <> target_id)
);

-- Tier 1 — Interaction graph (raw agent outputs per query)
CREATE TABLE IF NOT EXISTS utterances (
    id          TEXT PRIMARY KEY,
    query_id    TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    agent_id    TEXT NOT NULL,
    content     TEXT NOT NULL,
    epoch       INTEGER NOT NULL,
    timestamp   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS utterance_edges (
    source_id   TEXT NOT NULL REFERENCES utterances(id) ON DELETE CASCADE,
    target_id   TEXT NOT NULL REFERENCES utterances(id) ON DELETE CASCADE,
    query_id    TEXT NOT NULL REFERENCES queries(id)    ON DELETE CASCADE,
    PRIMARY KEY (source_id, target_id)
);

-- Eviction archive: query rows moved out of the live graph (insights never evict).
CREATE TABLE IF NOT EXISTS queries_archive (
    id              TEXT PRIMARY KEY,
    query_text      TEXT NOT NULL,
    status          TEXT NOT NULL,
    created_at      REAL NOT NULL,
    access_count    INTEGER NOT NULL DEFAULT 0,
    last_accessed   REAL NOT NULL,
    archived_at     REAL NOT NULL
);

-- FTS5 mirror for hybrid retrieval. Triggers keep it in sync with `queries`.
CREATE VIRTUAL TABLE IF NOT EXISTS queries_fts USING fts5(
    query_text,
    content='queries',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS queries_ai AFTER INSERT ON queries BEGIN
    INSERT INTO queries_fts(rowid, query_text) VALUES (new.rowid, new.query_text);
END;
CREATE TRIGGER IF NOT EXISTS queries_ad AFTER DELETE ON queries BEGIN
    INSERT INTO queries_fts(queries_fts, rowid, query_text)
        VALUES('delete', old.rowid, old.query_text);
END;
CREATE TRIGGER IF NOT EXISTS queries_au AFTER UPDATE ON queries BEGIN
    INSERT INTO queries_fts(queries_fts, rowid, query_text)
        VALUES('delete', old.rowid, old.query_text);
    INSERT INTO queries_fts(rowid, query_text) VALUES (new.rowid, new.query_text);
END;

-- Tier 3 — Insight graph
CREATE TABLE IF NOT EXISTS insight_candidates (
    id              TEXT PRIMARY KEY,
    content         TEXT NOT NULL,
    query_id        TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    embedding       BLOB NOT NULL,           -- raw f32 little-endian; b'' when no embedder
    vector_source   TEXT NOT NULL DEFAULT 'model',  -- 'model' | 'none' (stored without a vector)
    confidence      REAL NOT NULL DEFAULT 0.5,
    tags_json       TEXT NOT NULL DEFAULT '[]',
    created_at      REAL NOT NULL,
    last_evaluated_at REAL,
    promoted_to     TEXT,
    promoted_at     REAL
);

CREATE TABLE IF NOT EXISTS insights (
    id                  TEXT PRIMARY KEY,
    content             TEXT NOT NULL,
    supporting_queries  TEXT NOT NULL DEFAULT '[]',
    tags_json           TEXT NOT NULL DEFAULT '[]',
    created_at          REAL NOT NULL,
    last_validated_at   REAL NOT NULL,
    access_count        INTEGER NOT NULL DEFAULT 0,
    confidence          REAL NOT NULL DEFAULT 0.6,
    embedding           BLOB NOT NULL,           -- b'' when promoted from vector-less candidates
    vector_source       TEXT NOT NULL DEFAULT 'model'
);

CREATE TABLE IF NOT EXISTS insight_edges (
    source_insight_id   TEXT NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    target_insight_id   TEXT NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    via_query_id        TEXT NOT NULL REFERENCES queries(id)  ON DELETE CASCADE,
    created_at          REAL NOT NULL,
    PRIMARY KEY (source_insight_id, target_insight_id, via_query_id)
);

-- Inverted index — query_id -> insight_id, for fast meta-loop queries.
-- Maintained by application code (insight_graph.py) on insert/update.
CREATE TABLE IF NOT EXISTS insight_query_index (
    insight_id  TEXT NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    query_id    TEXT NOT NULL REFERENCES queries(id)  ON DELETE CASCADE,
    PRIMARY KEY (insight_id, query_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS insights_fts USING fts5(
    content, content='insights', content_rowid='rowid', tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS insights_ai AFTER INSERT ON insights BEGIN
    INSERT INTO insights_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER IF NOT EXISTS insights_ad AFTER DELETE ON insights BEGIN
    INSERT INTO insights_fts(insights_fts, rowid, content)
        VALUES('delete', old.rowid, old.content);
END;
CREATE TRIGGER IF NOT EXISTS insights_au AFTER UPDATE ON insights BEGIN
    INSERT INTO insights_fts(insights_fts, rowid, content)
        VALUES('delete', old.rowid, old.content);
    INSERT INTO insights_fts(rowid, content) VALUES (new.rowid, new.content);
END;

-- Meta-loop tag denormalization
CREATE TABLE IF NOT EXISTS query_tags (
    query_id    TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    axis        TEXT NOT NULL,              -- 'domain'|'pattern'|'pitfall'|'swarm'|'meta'
    value       TEXT NOT NULL,
    PRIMARY KEY (query_id, axis, value)
);
CREATE INDEX IF NOT EXISTS idx_qtags_axis_val ON query_tags(axis, value);
CREATE INDEX IF NOT EXISTS idx_qtags_query   ON query_tags(query_id);

CREATE TABLE IF NOT EXISTS insight_tags (
    insight_id  TEXT NOT NULL REFERENCES insights(id) ON DELETE CASCADE,
    axis        TEXT NOT NULL,
    value       TEXT NOT NULL,
    PRIMARY KEY (insight_id, axis, value)
);
CREATE INDEX IF NOT EXISTS idx_itags_axis_val ON insight_tags(axis, value);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_queries_status        ON queries(status);
CREATE INDEX IF NOT EXISTS idx_queries_created       ON queries(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_queries_last_accessed ON queries(last_accessed);
CREATE INDEX IF NOT EXISTS idx_query_edges_target    ON query_edges(target_id);
CREATE INDEX IF NOT EXISTS idx_query_edges_sim       ON query_edges(similarity DESC);
CREATE INDEX IF NOT EXISTS idx_cand_unpromoted       ON insight_candidates(promoted_at)
    WHERE promoted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_cand_query            ON insight_candidates(query_id);
CREATE INDEX IF NOT EXISTS idx_iqi_query             ON insight_query_index(query_id);
CREATE INDEX IF NOT EXISTS idx_insights_validated    ON insights(last_validated_at DESC);
CREATE INDEX IF NOT EXISTS idx_insights_conf         ON insights(confidence DESC);
CREATE INDEX IF NOT EXISTS idx_utterances_query      ON utterances(query_id);

-- Tier 3b — Subtask-level procedural skills (v0.5 WP4; Feng 2608.20274 + Wang OEP 2605.18930)
CREATE TABLE IF NOT EXISTS subtask_skills (
    id                  TEXT PRIMARY KEY,
    subtask_type        TEXT NOT NULL,          -- 'retrieval_query' | 'citation_verification' | 'contradiction_resolution' | 'synthesis_structure' | 'domain_analysis'
    skill_text          TEXT NOT NULL,
    specificity         REAL NOT NULL DEFAULT 0.0,
    abstractness        REAL NOT NULL DEFAULT 0.0,
    utility_score       REAL NOT NULL DEFAULT 0.0,
    provenance_query_id TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    grounding_ratio     REAL,
    transfer_validated  INTEGER NOT NULL DEFAULT 0,
    transfer_gain       REAL,
    poison_flagged      INTEGER NOT NULL DEFAULT 0,
    poison_reason       TEXT NOT NULL DEFAULT '',
    created_at          REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS subtask_skills_fts USING fts5(
    skill_text, subtask_type, content='subtask_skills', content_rowid='rowid', tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS subtask_skills_ai AFTER INSERT ON subtask_skills BEGIN
    INSERT INTO subtask_skills_fts(rowid, skill_text, subtask_type)
        VALUES (new.rowid, new.skill_text, new.subtask_type);
END;
CREATE TRIGGER IF NOT EXISTS subtask_skills_ad AFTER DELETE ON subtask_skills BEGIN
    INSERT INTO subtask_skills_fts(subtask_skills_fts, rowid, skill_text, subtask_type)
        VALUES('delete', old.rowid, old.skill_text, old.subtask_type);
END;
CREATE TRIGGER IF NOT EXISTS subtask_skills_au AFTER UPDATE ON subtask_skills BEGIN
    INSERT INTO subtask_skills_fts(subtask_skills_fts, rowid, skill_text, subtask_type)
        VALUES('delete', old.rowid, old.skill_text, old.subtask_type);
    INSERT INTO subtask_skills_fts(rowid, skill_text, subtask_type)
        VALUES (new.rowid, new.skill_text, new.subtask_type);
END;

CREATE INDEX IF NOT EXISTS idx_subtask_skills_utility ON subtask_skills(utility_score DESC)
    WHERE poison_flagged = 0 AND transfer_validated = 1;
CREATE INDEX IF NOT EXISTS idx_subtask_skills_type    ON subtask_skills(subtask_type);
