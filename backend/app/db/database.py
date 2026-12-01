"""
SQLite database: connection helper and schema.

SQLite stores the *application* data: which documents exist and their
processing status, conversations, chat messages and user settings.
Vectors do NOT live here — they live in ChromaDB (Phase 6). The two are
linked by `documents.id`, which is also stored in every Chroma record's
metadata.

We use the standard-library `sqlite3` module with plain SQL (no ORM) so every
query is visible. All queries use `?` placeholders — never string formatting —
which prevents SQL injection.
"""

import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

# `CREATE TABLE IF NOT EXISTS` makes this safe to run on every startup.
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id                  TEXT PRIMARY KEY,            -- UUID4
    filename            TEXT NOT NULL,               -- sanitised display name
    stored_path         TEXT NOT NULL,               -- storage/{id}{ext}
    file_type           TEXT NOT NULL,               -- pdf | docx | pptx | xlsx | txt
    size_bytes          INTEGER NOT NULL,
    content_hash        TEXT NOT NULL UNIQUE,        -- SHA-256, for duplicate detection
    status              TEXT NOT NULL
                        CHECK (status IN ('processing', 'ready', 'failed')),
    error_message       TEXT,
    page_count          INTEGER,
    chunk_count         INTEGER NOT NULL DEFAULT 0,
    chunk_size          INTEGER,                     -- settings used at ingestion time
    chunk_overlap       INTEGER,
    suggested_questions TEXT,                        -- JSON array
    created_at          TEXT NOT NULL,               -- ISO-8601 UTC
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,
    conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT NOT NULL,
    sources          TEXT,                           -- JSON array of source citations
    retrieval        TEXT,                           -- JSON retrieval info
    document_filter  TEXT,                           -- JSON array of document IDs used
    error            TEXT,                           -- set if generation failed
    usage            TEXT,                           -- JSON: model, tokens, latency (assistant only)
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages (conversation_id, created_at);

CREATE TABLE IF NOT EXISTS settings (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL                             -- JSON-encoded value
);
"""


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` never
# changes an existing table, so databases created earlier get them here.
# (A real project would use a migration tool such as Alembic; this is the
# minimal, transparent version of the same idea.)
_ADDED_COLUMNS = [
    ("messages", "usage", "TEXT"),  # Phase J
]


def _add_missing_columns(connection: sqlite3.Connection) -> None:
    for table, column, column_type in _ADDED_COLUMNS:
        existing = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            # Table/column names come from the constant above, never from user input.
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
            logger.info("database_column_added", extra={"table": table, "column": column})


def get_connection(db_path: Path) -> sqlite3.Connection:
    """
    Open a new connection. Callers are responsible for closing it.

    - `check_same_thread=False`: FastAPI may open and close a dependency in
      different worker threads. Each connection is still used by only one
      request at a time, so this is safe.
    - `row_factory = sqlite3.Row`: rows can be read like dicts (row["filename"]).
    - `foreign_keys = ON`: SQLite does not enforce foreign keys by default;
      we need it for ON DELETE CASCADE (deleting a conversation deletes its messages).
    """
    connection = sqlite3.connect(db_path, check_same_thread=False, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    # With WAL (set in init_db), NORMAL skips one disk sync per commit. Still crash-safe:
    # a power cut can lose the last few commits, but never corrupts the database.
    connection.execute("PRAGMA synchronous = NORMAL")
    return connection


def init_db(db_path: Path) -> None:
    """Create the database file, its folder and all tables if they don't exist yet."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = get_connection(db_path)
    try:
        # WAL (write-ahead logging) lets readers keep reading while a background
        # task writes, e.g. the UI polling document status during processing.
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA)
        _add_missing_columns(connection)
        connection.commit()
    finally:
        connection.close()
    logger.info("database_initialized", extra={"path": str(db_path)})


def check_db(db_path: Path) -> bool:
    """Health check: does the database exist, open, and contain our schema?"""
    if not db_path.exists():
        return False
    try:
        connection = get_connection(db_path)
        try:
            # Querying a real table (not just `SELECT 1`) also proves the schema exists.
            connection.execute("SELECT COUNT(*) FROM documents").fetchone()
        finally:
            connection.close()
        return True
    except sqlite3.Error:
        logger.exception("database_health_check_failed")
        return False
