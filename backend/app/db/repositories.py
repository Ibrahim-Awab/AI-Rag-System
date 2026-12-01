"""
Repositories: all SQL lives here.

A repository wraps one table with small, well-named methods. Services call
`repo.get(document_id)` instead of writing SQL, which keeps business logic
readable and lets us change storage details in one place.

Every query uses `?` placeholders. Never build SQL with f-strings from user input.
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

DocumentStatus = str  # "processing" | "ready" | "failed"


def utc_now() -> str:
    """Current time as ISO-8601 UTC, e.g. '2026-12-01T10:15:02.123456Z'. Sorts correctly as text."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class DocumentRecord:
    """One row of the `documents` table."""

    id: str
    filename: str
    stored_path: str
    file_type: str
    size_bytes: int
    content_hash: str
    status: DocumentStatus
    error_message: str | None
    page_count: int | None
    chunk_count: int
    chunk_size: int | None
    chunk_overlap: int | None
    suggested_questions: str | None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "DocumentRecord":
        return cls(**dict(row))


class DocumentRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.conn = connection

    def create(
        self,
        *,
        document_id: str,
        filename: str,
        stored_path: str,
        file_type: str,
        size_bytes: int,
        content_hash: str,
    ) -> DocumentRecord:
        """
        Insert a new document with status 'processing'.

        Raises sqlite3.IntegrityError if `content_hash` already exists (the
        UNIQUE constraint is the final guard against duplicate uploads, even
        if two identical files arrive at the same moment).
        """
        now = utc_now()
        with self.conn:  # commits on success, rolls back on exception
            self.conn.execute(
                """
                INSERT INTO documents
                    (id, filename, stored_path, file_type, size_bytes, content_hash,
                     status, chunk_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'processing', 0, ?, ?)
                """,
                (document_id, filename, stored_path, file_type, size_bytes, content_hash, now, now),
            )
        record = self.get(document_id)
        assert record is not None
        return record

    def get(self, document_id: str) -> DocumentRecord | None:
        row = self.conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return DocumentRecord.from_row(row) if row else None

    def get_by_hash(self, content_hash: str) -> DocumentRecord | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE content_hash = ?", (content_hash,)
        ).fetchone()
        return DocumentRecord.from_row(row) if row else None

    def list_all(self) -> list[DocumentRecord]:
        """Newest first. `rowid` breaks ties between rows created in the same microsecond."""
        rows = self.conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
        return [DocumentRecord.from_row(row) for row in rows]

    def mark_processing(self, document_id: str) -> bool:
        """
        Set status to 'processing' unless it already is. Returns False if it was
        already processing. Check-and-set happens in ONE statement, so two
        simultaneous "re-process" clicks can't both start a pipeline.
        """
        with self.conn:
            cursor = self.conn.execute(
                "UPDATE documents SET status = 'processing', error_message = NULL, updated_at = ? "
                "WHERE id = ? AND status != 'processing'",
                (utc_now(), document_id),
            )
        return cursor.rowcount == 1

    def mark_ready(
        self,
        document_id: str,
        *,
        chunk_count: int,
        page_count: int | None,
        chunk_size: int,
        chunk_overlap: int,
        suggested_questions: list[str] | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE documents
                SET status = 'ready', error_message = NULL, chunk_count = ?, page_count = ?,
                    chunk_size = ?, chunk_overlap = ?, suggested_questions = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    chunk_count, page_count, chunk_size, chunk_overlap,
                    json.dumps(suggested_questions) if suggested_questions else None,
                    utc_now(), document_id,
                ),
            )

    def mark_failed(self, document_id: str, error_message: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE documents SET status = 'failed', error_message = ?, chunk_count = 0, "
                "updated_at = ? WHERE id = ?",
                (error_message, utc_now(), document_id),
            )

    def delete(self, document_id: str) -> bool:
        with self.conn:
            cursor = self.conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0

    def fail_interrupted(self, message: str) -> int:
        """
        Mark every 'processing' document as failed. Called once at startup:
        background tasks run inside the server process, so if the server
        stopped mid-processing, that work is gone and would otherwise show
        'processing' forever.
        """
        with self.conn:
            cursor = self.conn.execute(
                "UPDATE documents SET status = 'failed', error_message = ?, updated_at = ? "
                "WHERE status = 'processing'",
                (message, utc_now()),
            )
        return cursor.rowcount


class SettingsRepository:
    """
    User overrides of runtime settings, one row per key, values stored as JSON.
    Only keys the user changed are stored; everything else falls back to .env.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.conn = connection

    def get_all(self) -> dict:
        rows = self.conn.execute("SELECT key, value FROM settings").fetchall()
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def set_many(self, values: dict) -> None:
        with self.conn:
            self.conn.executemany(
                # "Upsert": insert, or overwrite the value if the key exists.
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(key, json.dumps(value)) for key, value in values.items()],
            )

    def clear(self) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM settings")


# --- Conversations & messages (Phase 12) ------------------------------------------------

@dataclass
class ConversationRecord:
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass
class MessageRecord:
    """One row of `messages`. JSON columns are decoded into Python objects."""

    id: str
    conversation_id: str
    role: str                       # "user" | "assistant"
    content: str
    created_at: str
    sources: list | None = None
    retrieval: dict | None = None
    document_filter: list | None = None
    error: str | None = None        # on a USER message: answering it failed
    usage: dict | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "MessageRecord":
        data = dict(row)
        for key in ("sources", "retrieval", "document_filter", "usage"):
            data[key] = json.loads(data[key]) if data.get(key) else None
        return cls(**data)


class ConversationRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.conn = connection

    def create(self, conversation_id: str, title: str) -> ConversationRecord:
        now = utc_now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (conversation_id, title, now, now),
            )
        return ConversationRecord(id=conversation_id, title=title, created_at=now, updated_at=now)

    def get(self, conversation_id: str) -> ConversationRecord | None:
        row = self.conn.execute(
            """
            SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
            FROM conversations c WHERE c.id = ?
            """,
            (conversation_id,),
        ).fetchone()
        return ConversationRecord(**dict(row)) if row else None

    def list_all(self) -> list[ConversationRecord]:
        """Most recently active first."""
        rows = self.conn.execute(
            """
            SELECT c.*, COUNT(m.id) AS message_count
            FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.rowid DESC
            """
        ).fetchall()
        return [ConversationRecord(**dict(row)) for row in rows]

    def touch(self, conversation_id: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (utc_now(), conversation_id)
            )

    def delete(self, conversation_id: str) -> bool:
        """Deletes the conversation; ON DELETE CASCADE removes its messages."""
        with self.conn:
            cursor = self.conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cursor.rowcount > 0


class MessageRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.conn = connection

    def add(
        self,
        *,
        message_id: str,
        conversation_id: str,
        role: str,
        content: str,
        sources: list | None = None,
        retrieval: dict | None = None,
        document_filter: list | None = None,
        usage: dict | None = None,
    ) -> MessageRecord:
        now = utc_now()
        encode = lambda value: json.dumps(value) if value is not None else None  # noqa: E731
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO messages
                    (id, conversation_id, role, content, sources, retrieval, document_filter, usage, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content, encode(sources), encode(retrieval),
                 encode(document_filter), encode(usage), now),
            )
        return self.get(message_id)

    def get(self, message_id: str) -> MessageRecord | None:
        row = self.conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return MessageRecord.from_row(row) if row else None

    def list_for_conversation(self, conversation_id: str) -> list[MessageRecord]:
        """Oldest first. `WHERE conversation_id = ?` is what keeps conversations isolated."""
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid",
            (conversation_id,),
        ).fetchall()
        return [MessageRecord.from_row(row) for row in rows]

    def set_error(self, message_id: str, error: str | None) -> None:
        with self.conn:
            self.conn.execute("UPDATE messages SET error = ? WHERE id = ?", (error, message_id))
