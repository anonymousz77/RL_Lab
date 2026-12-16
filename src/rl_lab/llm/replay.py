"""Replay table: the stored LLM answers behind the committed runs, served without a live model.

A live model does not give the same answers twice, even for a fixed prompt, seed and model
build, so the committed LLM-teacher runs cannot be re-derived by asking the model again. The
replay table holds every answer those runs used, keyed exactly like the response cache
(:func:`rl_lab.llm.cache.request_key`). In replay mode (``llm.cache.mode: replay``) the
gateway serves answers only from this table, and a request it has no answer for stops the
run with :class:`ReplayMissError` instead of silently asking a model.

File format: gzip-compressed JSON Lines, written deterministically (sorted keys, fixed gzip
header), so exporting the same answers twice gives the same bytes. The first line is a header
``{"format": "rl-lab-replay", "version": 1, "entries": N}``; every other line is one answer::

    {"completion_tokens": 21, "key": "<sha256>", "model": "qwen2.5:7b-instruct",
     "prompt_tokens": 236, "purpose": "planner", "response": "<raw JSON reply>",
     "sample_idx": 0, "user": "Situation: Agent sees <blue key>, holds <nothing>."}
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl_lab.llm.backends.base import ChatRequest, ChatResponse
from rl_lab.llm.cache import CachedResponse, request_key

FORMAT = "rl-lab-replay"
VERSION = 1


class ReplayError(RuntimeError):
    """The replay table is missing, malformed, or was asked to store an answer."""


class ReplayMissError(RuntimeError):
    """A replayed run made a request the table has no (valid) answer for."""

    def __init__(self, purpose: str, key: str, user: str, sample_idx: int, stored: bool) -> None:
        what = "holds an answer that fails validation" if stored else "has no answer"
        situation = " ".join(user.split())
        if len(situation) > 160:
            situation = situation[:157] + "..."
        super().__init__(
            f"replay table {what} for this {purpose} request (sample {sample_idx}, key "
            f"{key[:12]}): {situation!r}. No committed run made this request: on other hardware "
            "or library versions the training numerics, and with them the situations and failed "
            "episodes, can differ. Run without --replay to ask the live model instead (its "
            "answers are then new, not the committed ones)."
        )
        self.purpose = purpose
        self.key = key
        self.stored = stored


@dataclass(frozen=True)
class TableInfo:
    path: str
    sha256: str
    entries: int

    def as_dict(self) -> dict[str, Any]:
        return {"table": self.path, "sha256": self.sha256, "entries": self.entries}


def _read(path: Path) -> tuple[bytes, list[str]]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise ReplayError(
            f"replay table not found at {path}; run from the repository root or pass its "
            "path (rl-lab train ... --replay PATH)"
        ) from exc
    try:
        text = gzip.decompress(raw).decode("utf-8") if path.suffix == ".gz" else raw.decode()
    except (OSError, UnicodeDecodeError) as exc:
        raise ReplayError(f"{path} is not a readable replay table: {exc}") from exc
    return raw, text.splitlines()


def _header(path: Path, lines: list[str]) -> int:
    try:
        head = json.loads(lines[0]) if lines else {}
    except json.JSONDecodeError as exc:
        raise ReplayError(f"{path} has no replay header: {exc}") from exc
    if head.get("format") != FORMAT or head.get("version") != VERSION:
        raise ReplayError(f"{path} is not a version-{VERSION} {FORMAT} table: {lines[0][:120]!r}")
    entries = int(head.get("entries", -1))
    if entries != len(lines) - 1:
        raise ReplayError(f"{path} declares {entries} entries but holds {len(lines) - 1}")
    return entries


class ReplayTable:
    """Read-only ``key -> answer`` store with the cache's ``get`` interface."""

    def __init__(self, entries: Mapping[str, CachedResponse], info: TableInfo) -> None:
        self._entries = dict(entries)
        self.info = info

    @classmethod
    def load(cls, path: str | Path) -> ReplayTable:
        path = Path(path)
        raw, lines = _read(path)
        count = _header(path, lines)
        entries: dict[str, CachedResponse] = {}
        for n, line in enumerate(lines[1:], start=2):
            try:
                row = json.loads(line)
                entries[str(row["key"])] = CachedResponse(
                    str(row["response"]),
                    int(row["prompt_tokens"]),
                    int(row["completion_tokens"]),
                    0.0,
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ReplayError(f"{path}:{n}: malformed entry ({exc})") from exc
        if len(entries) != count:
            raise ReplayError(f"{path} repeats a key ({count} lines, {len(entries)} keys)")
        return cls(entries, TableInfo(path.as_posix(), hashlib.sha256(raw).hexdigest(), count))

    @staticmethod
    def peek(path: str | Path) -> TableInfo:
        """Digest and size of a table without building the lookup map."""
        path = Path(path)
        raw, lines = _read(path)
        return TableInfo(path.as_posix(), hashlib.sha256(raw).hexdigest(), _header(path, lines))

    def get(self, key: str) -> CachedResponse | None:
        return self._entries.get(key)

    def put(self, *args: Any, **kwargs: Any) -> None:
        raise ReplayError("the replay table is read-only")

    def __len__(self) -> int:
        return len(self._entries)

    def close(self) -> None:
        return None


class OfflineBackend:
    """Stands in for the live model when none may be asked: every call is an error.

    It carries the configured backend's name because the name is part of every request key.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def chat(self, request: ChatRequest, timeout_s: float) -> ChatResponse:
        raise ReplayError(f"no live model may be asked here (backend {self.name!r} is offline)")

    def close(self) -> None:
        return None


class RecordingStore:
    """Read-only view of a response cache that remembers every key it served."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise ReplayError(f"response cache not found at {self.path}")
        self._conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        self.served: set[str] = set()

    def get(self, key: str) -> CachedResponse | None:
        row = self._conn.execute(
            "SELECT response, prompt_tokens, completion_tokens, latency_s FROM responses "
            "WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        self.served.add(key)
        return CachedResponse(str(row[0]), int(row[1]), int(row[2]), float(row[3]))

    def put(self, *args: Any, **kwargs: Any) -> None:
        raise ReplayError("the response cache is opened read-only for export")

    def rows(self, keys: Iterable[str]) -> list[dict[str, Any]]:
        """Replay-table rows for ``keys``, each checked against its stored request."""
        out: list[dict[str, Any]] = []
        for key in sorted(keys):
            found = self._conn.execute(
                "SELECT request, response, prompt_tokens, completion_tokens FROM responses "
                "WHERE key = ?",
                (key,),
            ).fetchone()
            if found is None:
                raise ReplayError(f"key {key} vanished from {self.path}")
            request = json.loads(found[0])
            if request_key(request) != key:
                raise ReplayError(f"stored request for {key} does not hash to its key")
            out.append(
                {
                    "key": key,
                    "purpose": purpose_of(request["schema"]),
                    "model": request["model"],
                    "sample_idx": int(request["sample_idx"]),
                    "user": request["user"],
                    "response": str(found[1]),
                    "prompt_tokens": int(found[2]),
                    "completion_tokens": int(found[3]),
                }
            )
        return out

    def close(self) -> None:
        self._conn.close()


def purpose_of(schema: Mapping[str, Any]) -> str:
    """planner or reflector, from the JSON schema the request constrained its reply to."""
    required = set(schema.get("required", ()))
    if required == {"reasoning", "plan"}:
        return "planner"
    if required == {"lesson"}:
        return "reflector"
    raise ReplayError(f"unknown request schema (required fields {sorted(required)})")


def write_table(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> TableInfo:
    """Write rows as a deterministic replay table (same rows -> same bytes)."""
    path = Path(path)
    if path.suffix != ".gz":
        raise ReplayError(f"replay tables are gzip files; name it *.jsonl.gz, not {path.name}")
    ordered = sorted(rows, key=lambda r: str(r["key"]))
    lines = [json.dumps({"entries": len(ordered), "format": FORMAT, "version": VERSION})]
    lines += [
        json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) for r in ordered
    ]
    body = ("\n".join(lines) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(body)
    data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return TableInfo(path.as_posix(), hashlib.sha256(data).hexdigest(), len(ordered))
