"""Persistent LLM response cache: SQLite in WAL mode, safe across worker processes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    backend TEXT NOT NULL,
    model TEXT NOT NULL,
    request TEXT NOT NULL,
    response TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_s REAL NOT NULL,
    created_at REAL NOT NULL
)
"""


def is_corruption(exc: sqlite3.DatabaseError) -> bool:
    """True only for a damaged or foreign file, never for lock contention."""
    if isinstance(exc, sqlite3.OperationalError):
        return False
    text = str(exc).lower()
    return "not a database" in text or "malformed" in text or "file is encrypted" in text


def request_key(payload: dict[str, Any]) -> str:
    """sha256 over the canonical JSON of everything that determines a response."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class ResponseCache:
    """Key -> validated response text. Only responses that passed validation are stored."""

    def __init__(self, path: str | Path, busy_timeout_ms: int = 30_000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.quarantined: Path | None = None
        self._conn = self._open_or_quarantine(busy_timeout_ms)

    def _open_or_quarantine(self, busy_timeout_ms: int, attempts: int = 20) -> sqlite3.Connection:
        """Open the cache; a corrupt file is moved aside (kept for inspection) and replaced.

        Several workers can find the same corrupt file at once. Only one rename wins; the
        others see the file gone (or, on Windows, still held open) and simply retry the open.
        """
        for attempt in range(attempts):
            try:
                return self._open_with_retry(busy_timeout_ms)
            except sqlite3.DatabaseError as exc:
                if not is_corruption(exc) or attempt == attempts - 1:
                    raise
            target = self.path.with_name(
                f"{self.path.name}.corrupt-{int(time.time())}-{os.getpid()}"
            )
            try:
                self.path.rename(target)
            except (FileNotFoundError, PermissionError):
                time.sleep(0.05 * (attempt + 1))
                continue
            self.quarantined = target
            for suffix in ("-wal", "-shm"):
                side = self.path.with_name(self.path.name + suffix)
                with contextlib.suppress(OSError):
                    side.rename(target.with_name(target.name + suffix))
        raise AssertionError("unreachable")

    def _open_with_retry(self, busy_timeout_ms: int, attempts: int = 20) -> sqlite3.Connection:
        """Open, retrying transient lock contention (several workers start at once)."""
        for attempt in range(attempts):
            try:
                return self._open(busy_timeout_ms)
            except sqlite3.OperationalError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
        raise AssertionError("unreachable")

    def _open(self, busy_timeout_ms: int) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=busy_timeout_ms / 1000, isolation_level=None)
        try:
            conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(SCHEMA)
            conn.execute("SELECT count(*) FROM responses").fetchone()  # surfaces corruption early
        except sqlite3.DatabaseError:
            conn.close()  # release the file handle so it can be quarantined (Windows)
            raise
        return conn

    def get(self, key: str) -> CachedResponse | None:
        row = self._conn.execute(
            "SELECT response, prompt_tokens, completion_tokens, latency_s FROM responses "
            "WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return CachedResponse(str(row[0]), int(row[1]), int(row[2]), float(row[3]))

    def put(
        self,
        key: str,
        backend: str,
        model: str,
        request: dict[str, Any],
        response: CachedResponse,
    ) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                backend,
                model,
                json.dumps(request, sort_keys=True, ensure_ascii=False),
                response.text,
                response.prompt_tokens,
                response.completion_tokens,
                response.latency_s,
                time.time(),
            ),
        )

    def __len__(self) -> int:
        return int(self._conn.execute("SELECT count(*) FROM responses").fetchone()[0])

    def close(self) -> None:
        self._conn.close()
