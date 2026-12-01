import sqlite3

import pytest

from app.db.database import check_db, get_connection, init_db


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "nested" / "app.db"
    init_db(path)
    return path


def test_init_creates_all_tables(db_path):
    conn = get_connection(db_path)
    tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"documents", "conversations", "messages", "settings"} <= tables


def test_init_is_idempotent(db_path):
    init_db(db_path)  # second run must not fail or wipe data
    assert check_db(db_path)


def test_foreign_keys_cascade_deletes_messages(db_path):
    conn = get_connection(db_path)
    with conn:  # `with conn` commits on success
        conn.execute("INSERT INTO conversations VALUES ('c1', 'Title', 't', 't')")
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content, created_at) "
            "VALUES ('m1', 'c1', 'user', 'hi', 't')"
        )
        conn.execute("DELETE FROM conversations WHERE id = 'c1'")
    assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
    conn.close()


def test_status_check_constraint(db_path):
    conn = get_connection(db_path)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO documents (id, filename, stored_path, file_type, size_bytes, content_hash, "
            "status, created_at, updated_at) VALUES ('d1','a.pdf','p','pdf',1,'h','banana','t','t')"
        )
    conn.close()


def test_check_db_false_when_missing(tmp_path):
    assert check_db(tmp_path / "missing.db") is False


def test_migration_adds_missing_column_to_old_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    # A messages table as created before Phase J (no `usage` column).
    conn.executescript("""
        CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, sources TEXT, retrieval TEXT, document_filter TEXT, error TEXT, created_at TEXT NOT NULL);
    """)
    conn.close()
    init_db(path)
    conn = get_connection(path)
    assert "usage" in {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
    conn.close()
