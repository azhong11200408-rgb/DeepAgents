"""Disk layout for cleaning jobs.

Everything large lives here: page images, page text, single-page cards and the
two final documents. The main agent only ever receives paths and counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.schemas import (
    CardIndexEntry,
    CleanPRD,
    PageCard,
    PageManifest,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_JOB_PATTERN = re.compile(r"^prd_[a-f0-9]{16,64}$")
PAGE_IMAGE_SUFFIX = ".png"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PrdStore:
    def __init__(self, root: str | Path | None = None) -> None:
        if root is not None:
            base = Path(root)
        elif configured := os.getenv("PRD_CLEAN_DATA_DIR"):
            base = Path(configured).expanduser()
        else:
            data_dir = os.getenv("CASE_AGENT_DATA_DIR")
            base = Path(data_dir).expanduser() if data_dir else _PROJECT_ROOT / ".data"
            base = base / "prd"
        self.root = base.resolve()
        self.jobs_root = self.root

    # ------------------------------------------------------------------ #
    # identifiers and paths
    # ------------------------------------------------------------------ #
    @staticmethod
    def job_id_for(content: bytes, profile: dict[str, Any]) -> str:
        digest = hashlib.sha256()
        digest.update(content)
        digest.update(json.dumps(profile, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        return f"prd_{digest.hexdigest()[:32]}"

    def validate_job(self, job_id: str) -> str:
        if not isinstance(job_id, str) or not _JOB_PATTERN.fullmatch(job_id):
            raise PrdCleanError("invalid_job", "清洗任务标识无效。", 400)
        return job_id

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_root / self.validate_job(job_id)

    def pages_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "pages"

    def page_image_path(self, job_id: str, page_no: int) -> Path:
        return self.pages_dir(job_id) / f"p{page_no:04d}{PAGE_IMAGE_SUFFIX}"

    def page_text_path(self, job_id: str, page_no: int) -> Path:
        return self.pages_dir(job_id) / f"p{page_no:04d}.txt"

    def page_card_path(self, job_id: str, page_no: int) -> Path:
        return self.pages_dir(job_id) / f"p{page_no:04d}.card.json"

    def manifest_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "manifest.json"

    def catalog_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "catalog.md"

    def clean_prd_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "clean_prd.json"

    def issues_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "prd_issues.md"

    def resolve_tool_path(self, path: str) -> Path:
        """Accept a path only when it points inside this store."""
        candidate = Path(str(path)).expanduser()
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise PrdCleanError("invalid_path", "路径无效。", 400) from exc
        if self.root not in resolved.parents and resolved != self.root:
            raise PrdCleanError("invalid_path", "只能读取本任务目录内的文件。", 400)
        return resolved

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #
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

    def write_json(self, path: Path, value: dict[str, Any] | Any) -> Path:
        payload = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        content = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self._atomic_write(path, content)
        return path

    def write_text(self, path: Path, text: str) -> Path:
        self._atomic_write(path, text.encode("utf-8"))
        return path

    def write_page(
        self,
        job_id: str,
        page_no: int,
        image: bytes,
        text: str,
    ) -> tuple[Path, Path]:
        image_path = self.page_image_path(job_id, page_no)
        text_path = self.page_text_path(job_id, page_no)
        self._atomic_write(image_path, image)
        self.write_text(text_path, text)
        return image_path, text_path

    def save_manifest(self, manifest: PageManifest) -> Path:
        return self.write_json(self.manifest_path(manifest.job_id), manifest)

    def read_manifest(self, job_id: str) -> PageManifest | None:
        path = self.manifest_path(job_id)
        if not path.exists():
            return None
        try:
            return PageManifest.model_validate_json(path.read_bytes())
        except (OSError, ValueError) as exc:
            raise PrdCleanError("manifest_invalid", "页面清单不可用，请重新运行 parse_prd。", 422) from exc

    def save_card(self, job_id: str, card: PageCard) -> Path:
        return self.write_json(self.page_card_path(job_id, card.page_no), card)

    def read_card(self, job_id: str, page_no: int) -> PageCard | None:
        path = self.page_card_path(job_id, page_no)
        if not path.exists():
            return None
        try:
            return PageCard.model_validate_json(path.read_bytes())
        except (OSError, ValueError) as exc:
            raise PrdCleanError(
                "card_invalid", f"第 {page_no} 页卡片不可解析。", 422
            ) from exc

    def card_index(self, job_id: str) -> list[CardIndexEntry]:
        manifest = self.read_manifest(job_id)
        if manifest is None:
            raise PrdCleanError("manifest_missing", "还没有页面清单，请先运行 parse_prd。", 404)
        entries: list[CardIndexEntry] = []
        for page in manifest.pages:
            if page.dropped:
                continue
            card = self.read_card(job_id, page.page_no)
            if card is None:
                entries.append(
                    CardIndexEntry(
                        page_no=page.page_no,
                        page_kind="missing",
                        title="（缺卡片）",
                        summary="该页没有产出卡片",
                    )
                )
                continue
            entries.append(
                CardIndexEntry(
                    page_no=card.page_no,
                    page_kind=card.page_kind,
                    title=card.title,
                    section_path=card.section_path,
                    summary=card.summary,
                    control_count=len(card.controls),
                    anomaly_count=len(card.anomalies),
                )
            )
        return entries

    def save_clean_prd(self, job_id: str, clean: CleanPRD) -> Path:
        return self.write_json(self.clean_prd_path(job_id), clean)

    def save_issues(self, job_id: str, markdown: str) -> Path:
        return self.write_text(self.issues_path(job_id), markdown.strip() + "\n")

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def page_dirs(self, job_id: str) -> dict[str, str]:
        directory = self.job_dir(job_id)
        return {
            "job_dir": str(directory),
            "pages_dir": str(self.pages_dir(job_id)),
            "manifest": str(self.manifest_path(job_id)),
            "clean_prd": str(self.clean_prd_path(job_id)),
            "issues": str(self.issues_path(job_id)),
        }


def utc_now() -> str:
    return _utc_now()