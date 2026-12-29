from __future__ import annotations

import random
import sqlite3
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .models import HandoffPayload, IncomingMessage, LeadSession, LeadState, ensure_utc

_LOCK_RETRY_DEADLINE_SEC = 5.0


class _PathLock:
    """Weak-referenceable RLock wrapper so _PATH_LOCKS evicts unused DB path entries."""

    __slots__ = ("_lock", "__weakref__")

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def __enter__(self) -> bool:
        return self._lock.__enter__()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._lock.__exit__(exc_type, exc_val, exc_tb)  # type: ignore[arg-type]


_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: weakref.WeakValueDictionary[Path, _PathLock] = weakref.WeakValueDictionary()


def _close_conn_box(box: list[sqlite3.Connection | None]) -> None:
    conn = box[0]
    if conn is not None:
        box[0] = None
        conn.close()


def _lock_for_path(db_path: Path) -> _PathLock:
    if str(db_path) == ":memory:":
        return _PathLock()
    key = db_path.resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = _PathLock()
            _PATH_LOCKS[key] = lock
        return lock

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lead_sessions (
    channel TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    state TEXT NOT NULL,
    service_need TEXT,
    estimated_budget_eur REAL,
    urgent INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (channel, sender_id)
);

CREATE TABLE IF NOT EXISTS processed_messages (
    channel TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    received_at TEXT NOT NULL,
    PRIMARY KEY (channel, sender_id, message_id)
);

CREATE TABLE IF NOT EXISTS handoff_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    reason TEXT NOT NULL,
    service_need TEXT,
    estimated_budget_eur REAL,
    urgent INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lead_nudges (
    channel TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    nudged_at TEXT NOT NULL,
    nudge_text TEXT NOT NULL,
    PRIMARY KEY (channel, sender_id)
);
"""


class LeadStore:
    """Concurrent SQLite WAL store with webhook message-id deduplication and atomic handoff queue."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize SQLite WAL database (busy_timeout=5000ms) and ensure session/queue tables exist."""
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for_path(self.db_path)
        self._tx_depth = 0
        self._conn_box: list[sqlite3.Connection | None] = [None]
        self._finalizer = weakref.finalize(self, _close_conn_box, self._conn_box)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
        except BaseException:
            conn.close()
            raise
        return conn

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn_box[0] is None:
            self._conn_box[0] = self._connect()
            if not self._finalizer.alive:
                self._finalizer = weakref.finalize(self, _close_conn_box, self._conn_box)
        return self._conn_box[0]

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._ensure_conn()

    def _drop_conn(self) -> None:
        _close_conn_box(self._conn_box)

    def _init_schema(self) -> None:
        with self._lock:
            deadline = time.monotonic() + _LOCK_RETRY_DEADLINE_SEC
            while True:
                try:
                    conn = self._ensure_conn()
                    row = conn.execute("PRAGMA journal_mode;").fetchone()
                    if not row or str(row[0]).lower() != "wal":
                        conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.executescript(SCHEMA_SQL)
                    self._migrate_processed_messages(conn)
                    break
                except sqlite3.OperationalError as exc:
                    err = str(exc).lower()
                    remaining = deadline - time.monotonic()
                    if ("locked" not in err and "busy" not in err) or remaining <= 0:
                        self._drop_conn()
                        raise
                    time.sleep(min(remaining, 0.02 + random.uniform(0.0, 0.03)))
                except BaseException:
                    self._drop_conn()
                    raise

    def _migrate_processed_messages(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("PRAGMA table_info(processed_messages);").fetchall()
        pk_cols = {r["name"] for r in rows if r["pk"] > 0}
        if not pk_cols or "sender_id" in pk_cols:
            return
        conn.execute("BEGIN IMMEDIATE;")
        try:
            rows = conn.execute("PRAGMA table_info(processed_messages);").fetchall()
            pk_cols = {r["name"] for r in rows if r["pk"] > 0}
            if pk_cols and "sender_id" not in pk_cols:
                all_cols = {r["name"] for r in rows}
                sender_expr = "COALESCE(sender_id, '')" if "sender_id" in all_cols else "''"
                conn.execute(
                    "CREATE TABLE processed_messages_new ("
                    "channel TEXT NOT NULL, sender_id TEXT NOT NULL, message_id TEXT NOT NULL, "
                    "received_at TEXT NOT NULL, PRIMARY KEY (channel, sender_id, message_id))"
                )
                conn.execute(
                    "INSERT INTO processed_messages_new (channel, sender_id, message_id, received_at) "
                    f"SELECT channel, {sender_expr}, message_id, received_at FROM processed_messages"
                )
                conn.execute("DROP TABLE processed_messages;")
                conn.execute("ALTER TABLE processed_messages_new RENAME TO processed_messages;")
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except BaseException:
                    try:
                        self._drop_conn()
                    except BaseException:
                        pass
            raise

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Serialize read-modify-write turns across threads and connections via BEGIN IMMEDIATE."""
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                deadline = time.monotonic() + _LOCK_RETRY_DEADLINE_SEC
                while True:
                    try:
                        self._conn.execute("BEGIN IMMEDIATE;")
                        break
                    except sqlite3.OperationalError as exc:
                        err = str(exc).lower()
                        remaining = deadline - time.monotonic()
                        if ("locked" not in err and "busy" not in err) or remaining <= 0:
                            raise
                        time.sleep(min(remaining, 0.02 + random.uniform(0.0, 0.03)))
            self._tx_depth += 1
            try:
                yield
                if is_outer and self._conn_box[0] is not None and self._conn_box[0].in_transaction:
                    self._conn_box[0].execute("COMMIT;")
            except BaseException:
                conn = self._conn_box[0]
                if is_outer and conn is not None and conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK;")
                    except BaseException:
                        try:
                            self._drop_conn()
                        except BaseException:
                            pass
                raise
            finally:
                self._tx_depth -= 1

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def is_duplicate(self, channel: str, message_id: str, sender_id: str | None = None) -> bool:
        """Return True if (channel, sender_id, message_id) has already been processed (or any sender if omitted)."""
        with self._lock:
            if sender_id is None:
                row = self._conn.execute(
                    "SELECT 1 FROM processed_messages WHERE channel = ? AND message_id = ?",
                    (channel, message_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT 1 FROM processed_messages WHERE channel = ? AND sender_id = ? AND message_id = ?",
                    (channel, sender_id, message_id),
                ).fetchone()
            return row is not None

    def get_persisted_session(self, channel: str, sender_id: str) -> LeadSession | None:
        """Load persisted LeadSession for (channel, sender_id), or None if no row exists yet."""
        with self._lock:
            row = self._conn.execute(
                "SELECT channel, sender_id, lang, state, service_need, estimated_budget_eur, urgent, updated_at "
                "FROM lead_sessions WHERE channel = ? AND sender_id = ?",
                (channel, sender_id),
            ).fetchone()
        if row is None:
            return None
        return LeadSession(
            channel=row["channel"],
            sender_id=row["sender_id"],
            lang=row["lang"],
            state=LeadState(row["state"]),
            service_need=row["service_need"],
            estimated_budget_eur=row["estimated_budget_eur"],
            urgent=bool(row["urgent"]),
            updated_at=ensure_utc(datetime.fromisoformat(row["updated_at"])),
        )

    def get_session(self, channel: str, sender_id: str) -> LeadSession:
        """Load persisted LeadSession for (channel, sender_id), or return a fresh NEW session."""
        persisted = self.get_persisted_session(channel, sender_id)
        if persisted is not None:
            return persisted
        return LeadSession(channel=channel, sender_id=sender_id)  # type: ignore[arg-type]

    def record_processed_message(self, msg: IncomingMessage) -> bool:
        """Atomically record (channel, sender_id, message_id) without modifying lead_sessions."""
        received_iso = ensure_utc(msg.received_at).isoformat(timespec="microseconds")
        with self.transaction():
            cur = self._conn.execute(
                "INSERT INTO processed_messages (channel, sender_id, message_id, received_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(channel, sender_id, message_id) DO NOTHING",
                (msg.channel, msg.sender_id, msg.message_id, received_iso),
            )
            return cur.rowcount > 0

    def commit_turn(
        self,
        msg: IncomingMessage,
        session: LeadSession,
        handoff: HandoffPayload | None = None,
    ) -> bool:
        """Atomically record message_id, upsert session state, and enqueue handoff. Returns False on duplicate race."""
        received_iso = ensure_utc(msg.received_at).isoformat(timespec="microseconds")
        updated_iso = ensure_utc(session.updated_at).isoformat(timespec="microseconds")
        with self.transaction():
            cur = self._conn.execute(
                "INSERT INTO processed_messages (channel, sender_id, message_id, received_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(channel, sender_id, message_id) DO NOTHING",
                (msg.channel, msg.sender_id, msg.message_id, received_iso),
            )
            if cur.rowcount == 0:
                return False
            self._conn.execute(
                """
                INSERT INTO lead_sessions (
                    channel, sender_id, lang, state, service_need, estimated_budget_eur, urgent, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel, sender_id) DO UPDATE SET
                    lang = excluded.lang,
                    state = excluded.state,
                    service_need = excluded.service_need,
                    estimated_budget_eur = excluded.estimated_budget_eur,
                    urgent = excluded.urgent,
                    updated_at = MAX(lead_sessions.updated_at, excluded.updated_at)
                """,
                (
                    session.channel,
                    session.sender_id,
                    session.lang,
                    session.state.value,
                    session.service_need,
                    session.estimated_budget_eur,
                    int(session.urgent),
                    updated_iso,
                ),
            )
            if handoff is not None:
                self._conn.execute(
                    """
                    INSERT INTO handoff_queue (
                        channel, sender_id, lang, reason, service_need, estimated_budget_eur, urgent, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        handoff.channel,
                        handoff.sender_id,
                        handoff.lang,
                        handoff.reason,
                        handoff.service_need,
                        handoff.estimated_budget_eur,
                        int(handoff.urgent),
                        received_iso,
                    ),
                )
        return True

    def pending_handoffs(self) -> list[dict[str, object]]:
        """Return all queued human-handoff tickets in FIFO order (oldest first)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT channel, sender_id, lang, reason, service_need, estimated_budget_eur, urgent, created_at "
                "FROM handoff_queue ORDER BY id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def find_stale_leads_for_nudge(
        self,
        now: datetime,
        *,
        min_idle_hours: float = 12.0,
        max_idle_hours: float = 36.0,
    ) -> list[LeadSession]:
        """Return unconverted AWAITING_SERVICE/AWAITING_BUDGET leads idle within [min, max] hours and never nudged."""
        now_utc = ensure_utc(now)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.channel, s.sender_id, s.lang, s.state, s.service_need,
                       s.estimated_budget_eur, s.urgent, s.updated_at
                FROM lead_sessions s
                LEFT JOIN lead_nudges n ON n.channel = s.channel AND n.sender_id = s.sender_id
                WHERE n.sender_id IS NULL
                  AND s.state IN ('awaiting_service', 'awaiting_budget')
                ORDER BY s.updated_at ASC
                """
            ).fetchall()
        min_sec = min_idle_hours * 3600.0
        max_sec = max_idle_hours * 3600.0
        out: list[LeadSession] = []
        for row in rows:
            updated_at = ensure_utc(datetime.fromisoformat(row["updated_at"]))
            idle_sec = (now_utc - updated_at).total_seconds()
            if min_sec <= idle_sec <= max_sec:
                out.append(
                    LeadSession(
                        channel=row["channel"],
                        sender_id=row["sender_id"],
                        lang=row["lang"],
                        state=LeadState(row["state"]),
                        service_need=row["service_need"],
                        estimated_budget_eur=row["estimated_budget_eur"],
                        urgent=bool(row["urgent"]),
                        updated_at=updated_at,
                    )
                )
        return out

    def record_nudge_sent(
        self,
        channel: str,
        sender_id: str,
        nudged_at: datetime,
        text: str,
        *,
        min_idle_hours: float | None = None,
        max_idle_hours: float | None = None,
    ) -> bool:
        """Persist single-touch nudge atomically; returns False if already nudged, not awaiting, or outside idle bounds."""
        now_utc = ensure_utc(nudged_at)
        nudged_iso = now_utc.isoformat(timespec="microseconds")
        with self.transaction():
            if min_idle_hours is not None and max_idle_hours is not None:
                row = self._conn.execute(
                    "SELECT state, updated_at FROM lead_sessions WHERE channel = ? AND sender_id = ?",
                    (channel, sender_id),
                ).fetchone()
                if row is None or row["state"] not in ("awaiting_service", "awaiting_budget"):
                    return False
                idle_sec = (now_utc - ensure_utc(datetime.fromisoformat(row["updated_at"]))).total_seconds()
                if not (min_idle_hours * 3600.0 <= idle_sec <= max_idle_hours * 3600.0):
                    return False
            cur = self._conn.execute(
                """
                INSERT INTO lead_nudges (channel, sender_id, nudged_at, nudge_text)
                SELECT ?, ?, ?, ?
                WHERE EXISTS (
                    SELECT 1 FROM lead_sessions
                    WHERE channel = ? AND sender_id = ?
                      AND state IN ('awaiting_service', 'awaiting_budget')
                )
                ON CONFLICT(channel, sender_id) DO NOTHING
                """,
                (channel, sender_id, nudged_iso, text, channel, sender_id),
            )
            return cur.rowcount > 0

    def release_nudge(self, channel: str, sender_id: str) -> None:
        """Release a pre-claimed nudge slot if outbound delivery failed."""
        with self.transaction():
            self._conn.execute(
                "DELETE FROM lead_nudges WHERE channel = ? AND sender_id = ?",
                (channel, sender_id),
            )

    def close(self) -> None:
        with self._lock:
            self._finalizer()

    def __enter__(self) -> LeadStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
