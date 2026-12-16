"""Disk persistence for uploaded documents, parsed Markdown and test suites."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from case_agent.errors import CaseAgentError
from case_agent.schemas import DocumentMetadata, TestSuite


_ID_PATTERN = re.compile(r"^(?:doc|suite)_[a-f0-9]{32}$")
_CACHE_KEY_PATTERN = re.compile(r"^[a-f0-9]{64}-[a-f0-9]{16}$")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARSED_CACHE_FILENAME = "parsed.v2.md"
PARSED_CACHE_METADATA_FILENAME = "parsed.v2.cache.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_filename(filename: str) -> str:
    name = PurePosixPath(filename.replace("\\", "/")).name.strip()
    if (
        not name
        or len(name) > 255
        or name in {".", ".."}
        or any(ord(char) < 32 for char in name)
    ):
        raise CaseAgentError("invalid_file", "文件名无效。", 400)
    return name


class DocumentStore:
    """A small local store; client-supplied filenames never become paths."""

    def __init__(self, root: str | Path | None = None) -> None:
        configured = root or os.getenv("CASE_AGENT_DATA_DIR")
        self.root = Path(configured).expanduser().resolve() if configured else _PROJECT_ROOT / ".data"
        self.documents_root = self.root / "documents"
        self.suites_root = self.root / "suites"
        self.parsed_root = self.root / "parsed"

    @staticmethod
    def _validate_id(value: str, prefix: str) -> str:
        if not _ID_PATTERN.fullmatch(value) or not value.startswith(f"{prefix}_"):
            raise CaseAgentError("invalid_id", "资源标识无效。", 400)
        return value

    @staticmethod
    def _atomic_write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(content)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _write_json(self, path: Path, value: dict[str, Any]) -> None:
        content = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
        self._atomic_write(path, content)

    def save_document(self, filename: str, content: bytes) -> dict[str, Any]:
        name = _safe_filename(filename)
        document_id = f"doc_{uuid.uuid4().hex}"
        metadata = DocumentMetadata(
            document_id=document_id,
            filename=name,
            size=len(content),
            created_at=_utc_now(),
        )
        suffix = PurePosixPath(name).suffix.lower()
        directory = self.documents_root / document_id
        self._atomic_write(directory / f"source{suffix}", content)
        self._write_json(directory / "metadata.json", metadata.model_dump())
        return metadata.model_dump()

    def get_metadata(self, document_id: str) -> DocumentMetadata:
        self._validate_id(document_id, "doc")
        path = self.documents_root / document_id / "metadata.json"
        try:
            return DocumentMetadata.model_validate_json(path.read_bytes())
        except FileNotFoundError as exc:
            raise CaseAgentError(
                "document_not_found",
                "找不到该文档，请重新上传。",
                404,
            ) from exc
        except (OSError, ValueError) as exc:
            raise CaseAgentError("document_invalid", "文档元数据不可用，请重新上传。", 422) from exc

    def read_source(self, document_id: str) -> tuple[DocumentMetadata, bytes]:
        metadata = self.get_metadata(document_id)
        suffix = PurePosixPath(metadata.filename).suffix.lower()
        path = self.documents_root / document_id / f"source{suffix}"
        try:
            return metadata, path.read_bytes()
        except FileNotFoundError as exc:
            raise CaseAgentError("document_not_found", "原始文档不存在，请重新上传。", 404) from exc
        except OSError as exc:
            raise CaseAgentError("document_unavailable", "无法读取原始文档。", 500) from exc

    @staticmethod
    def _validate_cache_key(cache_key: str) -> str:
        if not _CACHE_KEY_PATTERN.fullmatch(cache_key):
            raise CaseAgentError("cache_invalid", "文档缓存标识无效。", 500)
        return cache_key

    def get_parsed_markdown(self, document_id: str, cache_key: str | None = None) -> str | None:
        self.get_metadata(document_id)
        directory = self.documents_root / document_id
        if cache_key is not None:
            self._validate_cache_key(cache_key)
            try:
                cache_metadata = json.loads(
                    (directory / PARSED_CACHE_METADATA_FILENAME).read_text(encoding="utf-8")
                )
            except FileNotFoundError:
                return None
            except (OSError, ValueError) as exc:
                raise CaseAgentError("parsed_unavailable", "无法读取文档缓存信息。", 500) from exc
            if cache_metadata.get("cache_key") != cache_key:
                return None
        try:
            return (directory / PARSED_CACHE_FILENAME).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise CaseAgentError("parsed_unavailable", "无法读取文档解析缓存。", 500) from exc

    def save_parsed_markdown(
        self,
        document_id: str,
        markdown: str,
        cache_key: str | None = None,
    ) -> None:
        self.get_metadata(document_id)
        directory = self.documents_root / document_id
        self._atomic_write(directory / PARSED_CACHE_FILENAME, markdown.encode("utf-8"))
        if cache_key is not None:
            self._validate_cache_key(cache_key)
            self._write_json(
                directory / PARSED_CACHE_METADATA_FILENAME,
                {"cache_key": cache_key},
            )

    def get_shared_parsed_markdown(self, cache_key: str) -> str | None:
        self._validate_cache_key(cache_key)
        path = self.parsed_root / f"{cache_key}.md"
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise CaseAgentError("parsed_unavailable", "无法读取共享文档缓存。", 500) from exc

    def save_shared_parsed_markdown(self, cache_key: str, markdown: str) -> None:
        self._validate_cache_key(cache_key)
        self._atomic_write(
            self.parsed_root / f"{cache_key}.md",
            markdown.encode("utf-8"),
        )

    @staticmethod
    def new_suite_id() -> str:
        return f"suite_{uuid.uuid4().hex}"

    def save_suite(self, suite: TestSuite) -> None:
        self._validate_id(suite.suite_id, "suite")
        path = self.suites_root / suite.suite_id / "suite.json"
        self._write_json(path, suite.model_dump(mode="json"))

    def get_suite(self, suite_id: str) -> TestSuite:
        self._validate_id(suite_id, "suite")
        path = self.suites_root / suite_id / "suite.json"
        try:
            return TestSuite.model_validate_json(path.read_bytes())
        except FileNotFoundError as exc:
            raise CaseAgentError("suite_not_found", "找不到该测试套件。", 404) from exc
        except (OSError, ValueError) as exc:
            raise CaseAgentError("suite_invalid", "测试套件数据不可用。", 422) from exc
