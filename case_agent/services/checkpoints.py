"""Atomic stage-1 and stage-2 checkpoints so long generation runs resume cleanly after failure."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MAX_CHECKPOINTS = 20
_CHECKPOINT_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_checkpoint_key(
    *,
    document_markdown: str,
    model_id: str,
    locale: str,
    focus: str,
    applied_skills: list[str],
    chunk_size: int,
    batch_size: int,
) -> str:
    doc_hash = hashlib.sha256(document_markdown.encode("utf-8")).hexdigest()
    fingerprint = json.dumps(
        {
            "v": _CHECKPOINT_VERSION,
            "doc": doc_hash,
            "model": model_id,
            "locale": locale,
            "focus": focus.strip(),
            "skills": sorted(set(applied_skills)),
            "chunk_size": chunk_size,
            "batch_size": batch_size,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:24]


class CheckpointStore:
    """Thread-safe local disk store for resumable generation checkpoints."""

    def __init__(self, root: str | Path | None = None) -> None:
        configured = root or os.getenv("CASE_AGENT_DATA_DIR")
        base = Path(configured).expanduser().resolve() if configured else _PROJECT_ROOT / ".data"
        self.root = base / "checkpoints"
        self._lock = threading.RLock()

    def _path(self, key: str) -> Path:
        safe = "".join(ch for ch in key if ch.isalnum() or ch in {"_", "-"})[:64]
        return self.root / f"{safe}.json"

    def load(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        with self._lock:
            if not path.is_file():
                return None
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("version") == _CHECKPOINT_VERSION:
                    return data
            except (OSError, ValueError):
                return None
        return None

    def save(self, key: str, state: dict[str, Any]) -> None:
        path = self._path(key)
        payload = {
            **state,
            "version": _CHECKPOINT_VERSION,
            "key": key,
            "updated_at": _utc_now(),
        }
        with self._lock:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
                try:
                    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(path)
                finally:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                self._prune_locked()
            except OSError:
                pass

    def delete(self, key: str) -> None:
        path = self._path(key)
        with self._lock:
            path.unlink(missing_ok=True)

    def _prune_locked(self) -> None:
        try:
            files = sorted(
                (p for p in self.root.glob("*.json") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for stale in files[_MAX_CHECKPOINTS:]:
                stale.unlink(missing_ok=True)
        except OSError:
            pass


checkpoint_store = CheckpointStore()
