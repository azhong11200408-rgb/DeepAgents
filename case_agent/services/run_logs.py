"""OTel-aligned structured run & server logging with secret redaction and disk JSONL persistence."""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import threading
import traceback
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MAX_RUN_FILES = 50
_MAX_SERVER_RING = 600
_MAX_SERVER_LOG_BYTES = 2 * 1024 * 1024
_MAX_TEXT_FIELD = 3000
_MAX_TRACEBACK = 4000

_SECRET_ENV_VARS = (
    "DEEPSEEK_API_KEY",
    "TAVILY_API_KEY",
    "OPENAI_API_KEY",
    "VLM_API_KEY",
    "PRD_VISION_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
)

_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|tvly|ls|lsv2_pt)_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}"),
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret|password|authorization)\s*[:=]\s*['\"]?)([^\s'\",;}\]]+)"),
)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")

_current_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "deepagents_current_run_id", default=None
)
_current_stage: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "deepagents_current_stage", default=None
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_run_id(run_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", (run_id or "").strip()).strip(".")
    if not cleaned or cleaned in {".", ".."}:
        return f"run_{uuid.uuid4().hex[:16]}"
    return cleaned[:128]


def redact_secrets(text: str) -> str:
    """Mask API keys, bearer tokens and configured environment secrets before persisting logs."""
    if not text:
        return ""
    result = str(text)
    for var_name in _SECRET_ENV_VARS:
        secret = os.getenv(var_name, "").strip()
        if len(secret) >= 8 and secret in result:
            result = result.replace(secret, "[REDACTED]")
    result = _SECRET_PATTERNS[0].sub("[REDACTED]", result)
    result = _SECRET_PATTERNS[1].sub("[REDACTED]", result)
    result = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", result)
    result = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", result)
    return result


def _sanitize_value(value: Any, depth: int = 0) -> Any:
    if depth > 4:
        return "[truncated]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        redacted = redact_secrets(value)
        return redacted[:_MAX_TEXT_FIELD] + ("…" if len(redacted) > _MAX_TEXT_FIELD else "")
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for index, (key, val) in enumerate(value.items()):
            if index >= 40:
                break
            k = str(key)
            if any(token in k.lower() for token in ("api_key", "secret", "password", "authorization", "token")):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = _sanitize_value(val, depth + 1)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_value(item, depth + 1) for item in list(value)[:40]]
    return _sanitize_value(str(value), depth + 1)


def format_exception_info(
    exc: BaseException,
    *,
    error_code: str | None = None,
    include_traceback: bool = True,
) -> dict[str, Any]:
    """Extract a redacted structured error dict from any exception."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    code = error_code or getattr(exc, "code", None)
    raw_msg = redact_secrets(str(exc)).strip()
    if len(raw_msg) > 800:
        raw_msg = raw_msg[:797] + "…"
    info: dict[str, Any] = {
        "type": type(exc).__name__,
        "message": raw_msg or type(exc).__name__,
    }
    if code:
        info["code"] = str(code)
    if isinstance(status_code, int):
        info["status_code"] = status_code
    if include_traceback:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        tb = redact_secrets(tb).strip()
        if len(tb) > _MAX_TRACEBACK:
            tb = tb[-_MAX_TRACEBACK:]
        if tb:
            info["traceback"] = tb
    return info


def concise_exception_summary(exc: BaseException) -> str:
    """Build a short, redacted user-safe root-cause phrase for banners."""
    exc_type = type(exc).__name__
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    detail = redact_secrets(str(exc)).splitlines()[0].strip() if str(exc) else ""
    if len(detail) > 140:
        detail = detail[:137] + "…"
    prefix = f"{exc_type} (HTTP {status_code})" if isinstance(status_code, int) else exc_type
    return f"{prefix}: {detail}" if detail and detail != exc_type else prefix


class RunLogStore:
    """Thread-safe JSONL store for per-run diagnostics and global server logs."""

    def __init__(self, root: str | Path | None = None) -> None:
        configured = root or os.getenv("CASE_AGENT_DATA_DIR")
        base = Path(configured).expanduser().resolve() if configured else _PROJECT_ROOT / ".data"
        self.logs_root = base / "logs"
        self.runs_dir = self.logs_root / "runs"
        self.index_path = self.runs_dir / "index.json"
        self.server_log_path = self.logs_root / "server.jsonl"
        self._lock = threading.RLock()
        self._server_ring: deque[dict[str, Any]] = deque(maxlen=_MAX_SERVER_RING)
        self._runs_index: dict[str, dict[str, Any]] = {}
        self._load_index()
        self._load_server_tail()

    def _load_index(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            items = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and isinstance(item.get("run_id"), str):
                        self._runs_index[item["run_id"]] = item
        except (OSError, ValueError):
            self._runs_index = {}

    def _load_server_tail(self) -> None:
        if not self.server_log_path.is_file():
            return
        try:
            lines = self.server_log_path.read_text(encoding="utf-8").splitlines()
            for line in lines[-_MAX_SERVER_RING:]:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        self._server_ring.append(item)
                except ValueError:
                    continue
        except OSError:
            return

    def _atomic_write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def _save_index_locked(self) -> None:
        ordered = sorted(
            self._runs_index.values(),
            key=lambda item: item.get("updated_at") or item.get("started_at") or "",
            reverse=True,
        )
        # 自动清理超出保留上限的旧任务日志
        if len(ordered) > _MAX_RUN_FILES:
            for stale in ordered[_MAX_RUN_FILES:]:
                stale_id = stale.get("run_id")
                if stale_id:
                    self._runs_index.pop(stale_id, None)
                    stale_file = self.runs_dir / f"{_safe_run_id(stale_id)}.jsonl"
                    stale_file.unlink(missing_ok=True)
            ordered = ordered[:_MAX_RUN_FILES]
        try:
            self._atomic_write_json(self.index_path, ordered)
        except OSError:
            pass

    def _append_jsonl_locked(self, path: Path, entry: dict[str, Any], *, max_bytes: int | None = None) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if max_bytes is not None and path.is_file() and path.stat().st_size > max_bytes:
                lines = path.read_text(encoding="utf-8").splitlines()
                trimmed = "\n".join(lines[-300:]) + "\n"
                path.write_text(trimmed, encoding="utf-8")
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def start_run(
        self,
        run_id: str,
        *,
        tool: str,
        title: str = "",
        stage: str = "preparing",
    ) -> dict[str, Any]:
        safe_id = _safe_run_id(run_id)
        now = _utc_now()
        with self._lock:
            existing = self._runs_index.get(safe_id)
            record = {
                "run_id": safe_id,
                "tool": tool,
                "title": redact_secrets(title)[:200] if title else (existing.get("title", "") if existing else ""),
                "status": "running",
                "started_at": existing.get("started_at", now) if existing else now,
                "updated_at": now,
                "finished_at": None,
                "elapsed_ms": existing.get("elapsed_ms", 0) if existing else 0,
                "failed_stage": None,
                "error_code": None,
                "error_summary": None,
                "warn_count": existing.get("warn_count", 0) if existing else 0,
                "error_count": existing.get("error_count", 0) if existing else 0,
                "entry_count": existing.get("entry_count", 0) if existing else 0,
                "checkpoint_progress": None,
                "stage": stage,
            }
            self._runs_index[safe_id] = record
            self._save_index_locked()
            return dict(record)

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        elapsed_ms: int | None = None,
        failed_stage: str | None = None,
        error_code: str | None = None,
        error_summary: str | None = None,
        checkpoint_progress: str | None = None,
    ) -> dict[str, Any] | None:
        safe_id = _safe_run_id(run_id)
        now = _utc_now()
        with self._lock:
            record = self._runs_index.get(safe_id)
            if record is None:
                record = {
                    "run_id": safe_id,
                    "tool": "unknown",
                    "title": "",
                    "started_at": now,
                    "warn_count": 0,
                    "error_count": 0,
                    "entry_count": 0,
                }
            record["status"] = status
            record["updated_at"] = now
            record["finished_at"] = now
            if elapsed_ms is not None:
                record["elapsed_ms"] = max(0, int(elapsed_ms))
            if failed_stage is not None:
                record["failed_stage"] = failed_stage
            if error_code is not None:
                record["error_code"] = error_code
            if error_summary is not None:
                record["error_summary"] = redact_secrets(error_summary)[:500]
            if checkpoint_progress is not None:
                record["checkpoint_progress"] = redact_secrets(checkpoint_progress)[:300]
            self._runs_index[safe_id] = record
            self._save_index_locked()
            return dict(record)

    def update_run_meta(self, run_id: str, **fields: Any) -> None:
        safe_id = _safe_run_id(run_id)
        with self._lock:
            record = self._runs_index.get(safe_id)
            if record is None:
                return
            for key, value in fields.items():
                if value is not None:
                    record[key] = _sanitize_value(value)
            record["updated_at"] = _utc_now()
            self._save_index_locked()

    def append(
        self,
        *,
        level: str,
        event: str,
        message: str,
        logger_name: str = "case_agent",
        run_id: str | None = None,
        stage: str | None = None,
        span: str | None = None,
        duration_ms: int | None = None,
        attributes: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        include_in_server: bool = True,
    ) -> dict[str, Any]:
        normalized_level = level.upper()
        if normalized_level == "WARNING":
            normalized_level = "WARN"
        elif normalized_level == "CRITICAL":
            normalized_level = "ERROR"

        active_run_id = run_id if run_id is not None else _current_run_id.get()
        safe_id = _safe_run_id(active_run_id) if active_run_id else None
        active_stage = stage or _current_stage.get()

        entry: dict[str, Any] = {
            "ts": _utc_now(),
            "level": normalized_level,
            "event": event,
            "logger": logger_name,
            "message": _sanitize_value(message),
        }
        if safe_id:
            entry["run_id"] = safe_id
        if active_stage:
            entry["stage"] = active_stage
        if span:
            entry["span"] = span
        if duration_ms is not None:
            entry["duration_ms"] = max(0, int(duration_ms))
        if attributes:
            entry["attributes"] = _sanitize_value(attributes)
        if error:
            entry["error"] = _sanitize_value(error)

        with self._lock:
            if include_in_server:
                self._server_ring.append(entry)
                self._append_jsonl_locked(
                    self.server_log_path,
                    entry,
                    max_bytes=_MAX_SERVER_LOG_BYTES,
                )
            if safe_id:
                run_file = self.runs_dir / f"{safe_id}.jsonl"
                self._append_jsonl_locked(run_file, entry)
                record = self._runs_index.get(safe_id)
                if record is None:
                    record = {
                        "run_id": safe_id,
                        "tool": "unknown",
                        "title": "",
                        "status": "running",
                        "started_at": entry["ts"],
                        "updated_at": entry["ts"],
                        "finished_at": None,
                        "elapsed_ms": 0,
                        "failed_stage": None,
                        "error_code": None,
                        "error_summary": None,
                        "warn_count": 0,
                        "error_count": 0,
                        "entry_count": 0,
                        "checkpoint_progress": None,
                    }
                    self._runs_index[safe_id] = record
                record["entry_count"] = int(record.get("entry_count", 0)) + 1
                if normalized_level == "WARN":
                    record["warn_count"] = int(record.get("warn_count", 0)) + 1
                elif normalized_level == "ERROR":
                    record["error_count"] = int(record.get("error_count", 0)) + 1
                record["updated_at"] = entry["ts"]
                if active_stage:
                    record["stage"] = active_stage
                self._save_index_locked()
        return entry

    def list_runs(self, *, status: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
        limit = max(1, min(limit, _MAX_RUN_FILES))
        with self._lock:
            items = list(self._runs_index.values())
        if status:
            items = [item for item in items if item.get("status") == status]
        items.sort(
            key=lambda item: item.get("updated_at") or item.get("started_at") or "",
            reverse=True,
        )
        return [dict(item) for item in items[:limit]]

    def get_run(
        self,
        run_id: str,
        *,
        level: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any] | None:
        safe_id = _safe_run_id(run_id)
        with self._lock:
            summary = self._runs_index.get(safe_id)
            run_file = self.runs_dir / f"{safe_id}.jsonl"
            if summary is None and not run_file.is_file():
                return None
            entries = self._read_jsonl(run_file)
            summary_copy = dict(summary) if summary else {
                "run_id": safe_id,
                "tool": "unknown",
                "title": "",
                "status": "unknown",
                "entry_count": len(entries),
            }
        filtered = _filter_entries(entries, level=level, query=query)
        return {
            "summary": summary_copy,
            "total": len(entries),
            "entries": filtered,
        }

    def get_server_logs(
        self,
        *,
        level: str | None = None,
        query: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(limit, _MAX_SERVER_RING))
        with self._lock:
            entries = list(self._server_ring)
        filtered = _filter_entries(entries, level=level, query=query)
        return filtered[-limit:]

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        entries.append(item)
                except ValueError:
                    continue
        except OSError:
            return []
        return entries


def _filter_entries(
    entries: list[dict[str, Any]],
    *,
    level: str | None = None,
    query: str | None = None,
) -> list[dict[str, Any]]:
    result = entries
    if level:
        lv = level.upper()
        if lv == "WARNING":
            lv = "WARN"
        if lv in {"INFO", "WARN", "ERROR"}:
            result = [e for e in result if e.get("level") == lv]
    if query and query.strip():
        needle = query.strip().lower()
        matched: list[dict[str, Any]] = []
        for entry in result:
            blob = json.dumps(entry, ensure_ascii=False).lower()
            if needle in blob:
                matched.append(entry)
        result = matched
    return result


def format_logs_as_text(
    entries: list[dict[str, Any]],
    summary: dict[str, Any] | None = None,
) -> str:
    """Render structured log entries as clean plain text for download or issue reports."""
    lines: list[str] = []
    if summary:
        lines.extend(
            [
                f"=== DeepAgents 运行日志 ({summary.get('run_id', '-')}) ===",
                f"工具: {summary.get('tool', '-')} | 目标: {summary.get('title') or '-'} | 状态: {summary.get('status', '-')}",
                f"开始: {summary.get('started_at') or '-'} | 耗时: {summary.get('elapsed_ms', 0)}ms",
            ]
        )
        if summary.get("error_code") or summary.get("error_summary"):
            lines.append(
                f"错误: [{summary.get('error_code') or '-'}] {summary.get('error_summary') or ''}"
            )
        if summary.get("checkpoint_progress"):
            lines.append(f"断点进度: {summary.get('checkpoint_progress')}")
        lines.append("")

    for entry in entries:
        ts = entry.get("ts", "")
        level = entry.get("level", "INFO")
        stage = entry.get("stage") or "-"
        span = f" [{entry['span']}]" if entry.get("span") else ""
        dur = f" ({entry['duration_ms']}ms)" if entry.get("duration_ms") is not None else ""
        lines.append(f"{ts} [{level}] [{stage}]{span} {entry.get('message', '')}{dur}")
        if entry.get("attributes"):
            lines.append(
                "  attributes: " + json.dumps(entry["attributes"], ensure_ascii=False)
            )
        err = entry.get("error")
        if isinstance(err, dict):
            code = f" code={err['code']}" if err.get("code") else ""
            status = f" status={err['status_code']}" if err.get("status_code") else ""
            lines.append(
                f"  error: {err.get('type', 'Error')}{code}{status}: {err.get('message', '')}"
            )
            if err.get("traceback"):
                for tb_line in str(err["traceback"]).splitlines():
                    lines.append(f"    {tb_line}")
    return "\n".join(lines).rstrip() + "\n"


class _RunLogHandler(logging.Handler):
    """Routes Python stdlib logs from case_agent / prd_cleaner into RunLogStore."""

    def __init__(self, store: RunLogStore) -> None:
        super().__init__(level=logging.INFO)
        self.store = store

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("case_agent.services.run_logs"):
            return
        try:
            message = record.getMessage()
            error_info: dict[str, Any] | None = None
            if record.exc_info and record.exc_info[1] is not None:
                error_info = format_exception_info(record.exc_info[1], include_traceback=True)
            self.store.append(
                level=record.levelname,
                event="stdlib_log",
                message=message,
                logger_name=record.name,
                error=error_info,
                include_in_server=True,
            )
        except Exception:
            # 日志采集不得影响主业务执行
            return


run_log_store = RunLogStore()
_handler_installed = False
_handler_lock = threading.Lock()


def install_run_log_handler(store: RunLogStore | None = None) -> None:
    """Idempotently attach the structured handler to domain loggers."""
    global _handler_installed
    target_store = store or run_log_store
    with _handler_lock:
        if _handler_installed and target_store is run_log_store:
            return
        handler = _RunLogHandler(target_store)
        for name in ("case_agent", "prd_cleaner"):
            domain_logger = logging.getLogger(name)
            if not any(isinstance(existing, _RunLogHandler) for existing in domain_logger.handlers):
                domain_logger.addHandler(handler)
            if domain_logger.level == logging.NOTSET or domain_logger.level > logging.INFO:
                domain_logger.setLevel(logging.INFO)
        if target_store is run_log_store:
            _handler_installed = True


def get_current_run_id() -> str | None:
    return _current_run_id.get()


def set_log_stage(stage: str) -> None:
    _current_stage.set(stage)


def log_run_event(
    event: str,
    message: str,
    *,
    level: str = "INFO",
    stage: str | None = None,
    span: str | None = None,
    duration_ms: int | None = None,
    attributes: dict[str, Any] | None = None,
    exc: BaseException | None = None,
    error_code: str | None = None,
    include_traceback: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    error_info = (
        format_exception_info(exc, error_code=error_code, include_traceback=include_traceback)
        if exc is not None
        else None
    )
    return run_log_store.append(
        level=level,
        event=event,
        message=message,
        stage=stage,
        span=span,
        duration_ms=duration_ms,
        attributes=attributes,
        error=error_info,
        run_id=run_id,
    )


@contextmanager
def bind_run_logging(
    run_id: str,
    *,
    tool: str,
    title: str = "",
    stage: str = "preparing",
):
    """Bind run_id & stage into ContextVar so all child async tasks route logs automatically."""
    install_run_log_handler()
    safe_id = _safe_run_id(run_id)
    run_log_store.start_run(safe_id, tool=tool, title=title, stage=stage)
    token_run = _current_run_id.set(safe_id)
    token_stage = _current_stage.set(stage)
    try:
        yield safe_id
    finally:
        _current_run_id.reset(token_run)
        _current_stage.reset(token_stage)
