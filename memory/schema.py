from __future__ import annotations

SCHEMA_VERSION = 1

CREATE_NODES_TABLE = """
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    bucket TEXT NOT NULL,
    entity TEXT NOT NULL,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

CREATE_LINKS_TABLE = """
CREATE TABLE IF NOT EXISTS links (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES nodes(id),
    target_id TEXT NOT NULL REFERENCES nodes(id),
    relation TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_nodes_bucket_entity ON nodes(bucket, entity);",
    "CREATE INDEX IF NOT EXISTS idx_links_source ON links(source_id);",
]

ALL_STATEMENTS = [CREATE_NODES_TABLE, CREATE_LINKS_TABLE, *CREATE_INDEXES]
