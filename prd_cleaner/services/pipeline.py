"""Deterministic stage 1: split a PRD into pages, clean, and write the manifest.

Prefers the ultra-fast local PyMuPDF (+ optional local Office-to-PDF) splitter and
falls back transparently to remote docling-serve when needed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.schemas import (
    ManifestDocument,
    PageEntry,
    PageManifest,
    WatermarkHit,
)
from prd_cleaner.services.docling import DoclingPageClient, DoclingPages
from prd_cleaner.services.local_parser import (
    LocalPages,
    compress_page_image,
    jpeg_quality,
    max_image_edge,
    parse_document_locally,
    render_dpi,
)
from prd_cleaner.services.sanitize import (
    PageBundle,
    collect_pages,
    detect_watermarks,
    find_catalog_pages,
    page_drop_reason,
    significant_chars,
    strip_watermarks,
)
from prd_cleaner.services.storage import PrdStore, utc_now


logger = logging.getLogger(__name__)
DEFAULT_MAX_PAGES = 150
ProgressFn = Callable[[str, dict[str, Any]], Awaitable[None] | None]
_prepare_locks: dict[str, asyncio.Lock] = {}


def _max_pages() -> int:
    raw = os.getenv("PRD_MAX_PAGES", str(DEFAULT_MAX_PAGES)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise PrdCleanError("prd_config", "PRD_MAX_PAGES 必须是整数。", 503) from exc
    return max(value, 1)


def _converter_mode() -> str:
    raw = os.getenv("PRD_CONVERTER", "auto").strip().lower()
    return raw if raw in {"auto", "local", "docling"} else "auto"


def render_page_text(page_no: int, text: str, pictures: int, chars: int) -> str:
    header = f"<!-- PRD 第 {page_no} 页 | 图片 {pictures} 张 | 有效字符 {chars} -->"
    body = text.strip() or "（本页没有可提取的文字，请完全依据整页图判断）"
    return f"{header}\n\n{body}\n"


def _profile_for(
    *,
    filename: str,
    use_docling: bool,
    client: DoclingPageClient | None,
) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    if not use_docling:
        return {
            "version": 2,
            "converter": "local",
            "suffix": suffix,
            "render_dpi": render_dpi(),
            "max_image_edge": max_image_edge(),
            "jpeg_quality": jpeg_quality(),
        }
    active = client or DoclingPageClient()
    return {
        "version": 1,
        "images_scale": active.images_scale,
        "ocr_preset": active.ocr_preset,
        "table_mode": active.table_mode,
        "picture_description": False,
        "page_images": True,
    }


async def prepare_job(
    *,
    store: PrdStore,
    filename: str,
    content: bytes,
    document: dict[str, Any],
    client: DoclingPageClient | None = None,
    progress: ProgressFn | None = None,
    force: bool = False,
) -> tuple[PageManifest, bool]:
    """Convert and clean one document. Returns ``(manifest, reused_cache)``."""
    if not content:
        raise PrdCleanError("empty_file", "文件内容为空。", 400)

    mode = _converter_mode()
    suffix = Path(filename).suffix.lower()
    # Explicit Docling client injection (including unit tests) or PRD_CONVERTER=docling uses Docling.
    prefer_docling = client is not None or mode == "docling" or suffix not in {
        ".pdf",
        ".docx",
        ".pptx",
        ".md",
        ".txt",
    }

    profile = _profile_for(filename=filename, use_docling=prefer_docling, client=client)
    job_id = store.job_id_for(content, profile)

    async def emit(stage: str, **details: Any) -> None:
        if progress is None:
            return
        result = progress(stage, details)
        if isinstance(result, Awaitable):
            await result

    if not force:
        cached = store.read_manifest(job_id)
        if cached is not None and cached.kept_count > 0:
            await emit(
                "parsed",
                detail=f"已复用拆页缓存（{cached.converter}）",
                page_count=cached.page_count,
                kept=cached.kept_count,
                dropped=cached.dropped_count,
                watermarks=len(cached.watermarks),
                converter=cached.converter,
                reused=True,
                document_id=document.get("document_id"),
            )
            return cached, True

    lock = _prepare_locks.setdefault(job_id, asyncio.Lock())
    if lock.locked():
        await emit("converting", detail="相同文档正在拆分，完成后将直接复用缓存")

    async with lock:
        if not force:
            cached = store.read_manifest(job_id)
            if cached is not None and cached.kept_count > 0:
                await emit(
                    "parsed",
                    detail=f"已复用拆页缓存（{cached.converter}）",
                    page_count=cached.page_count,
                    kept=cached.kept_count,
                    dropped=cached.dropped_count,
                    watermarks=len(cached.watermarks),
                    converter=cached.converter,
                    reused=True,
                    document_id=document.get("document_id"),
                )
                return cached, True

        started = time.monotonic()
        max_pages = _max_pages()
        local_pages: LocalPages | None = None

        if not prefer_docling:
            detail = (
                "正在本地转换 Office 文档并极速拆页（PyMuPDF）"
                if suffix in {".docx", ".pptx"}
                else "正在使用本地极速引擎（PyMuPDF）拆页与视觉分析"
                if suffix == ".pdf"
                else "正在本地按章节切分文本文档"
            )
            await emit("converting", detail=detail)
            local_pages = await parse_document_locally(filename, content, max_pages=max_pages)
            if local_pages is None and mode == "local":
                raise PrdCleanError(
                    "local_converter_unavailable",
                    f"本地无法转换 {suffix} 文档，请安装 Microsoft Office / LibreOffice 或设置 PRD_CONVERTER=auto。",
                    503,
                )

        bundles: dict[int, PageBundle]
        page_images: dict[int, bytes]
        page_visuals: dict[int, bool]
        watermarks: list[WatermarkHit]
        removed: dict[int, int]
        converter_name: str
        converter_meta: dict[str, Any]
        page_count: int

        if local_pages is not None:
            bundles = local_pages.bundles
            page_images = local_pages.page_images
            page_visuals = local_pages.page_visuals
            page_count = local_pages.page_count
            converter_name = local_pages.converter
            watermarks = list(local_pages.meta.get("watermarks") or [])
            removed = dict(local_pages.meta.get("removed_lines") or {})
            converter_meta = {
                key: value
                for key, value in local_pages.meta.items()
                if key not in {"watermarks", "removed_lines", "watermarks_pre_stripped"}
            }
            converter_meta["page_images_returned"] = len(page_images)
            await emit(
                "cleaning",
                detail=f"本地拆页完成（{converter_name}，耗时 {time.monotonic() - started:.1f}s），正在生成清单",
                page_count=page_count,
                converter=converter_name,
            )
        else:
            # Fallback or explicit docling-serve path.
            active_client = client or DoclingPageClient()
            if not prefer_docling:
                # Re-key to docling profile if auto fell back to docling.
                profile = _profile_for(filename=filename, use_docling=True, client=active_client)
                job_id = store.job_id_for(content, profile)
                if not force:
                    cached = store.read_manifest(job_id)
                    if cached is not None and cached.kept_count > 0:
                        return cached, True
            await emit(
                "converting",
                detail="正在调用 docling-serve：关闭图片描述，导出每页整页高清图",
            )
            pages: DoclingPages = await active_client.convert(filename, content)
            if pages.page_count > max_pages:
                raise PrdCleanError(
                    "too_many_pages",
                    f"文档共 {pages.page_count} 页，超过 {max_pages} 页上限，请按业务模块拆分后重试。",
                    422,
                )
            await emit("cleaning", detail="正在擦除重复水印、丢弃空白模板页", page_count=pages.page_count)
            bundles = collect_pages(pages.json_content, pages.page_count)
            watermarks = detect_watermarks(bundles)
            removed = strip_watermarks(bundles, watermarks)
            page_images = {
                page_no: (compress_page_image(img) if len(img) > 100_000 else img)
                for page_no, img in pages.page_images.items()
            }
            page_visuals = {
                page_no: (bundle.pictures > 0 or significant_chars(bundle.text()) < 20)
                for page_no, bundle in bundles.items()
            }
            page_count = pages.page_count
            converter_name = "docling"
            converter_meta = {
                "picture_description": False,
                "page_images": True,
                "images_scale": active_client.images_scale,
                "ocr_preset": active_client.ocr_preset,
                "table_mode": active_client.table_mode,
                "page_images_returned": len(page_images),
            }

        catalog_pages = find_catalog_pages(bundles)
        entries: list[PageEntry] = []
        catalog_parts: list[str] = []
        text_only_doc = converter_name == "local_text"

        for page_no in sorted(bundles):
            bundle = bundles[page_no]
            text = bundle.text()
            chars = significant_chars(text)
            has_visual = bool(page_visuals.get(page_no, True))
            if page_no in catalog_pages and text.strip():
                catalog_parts.append(f"<!-- 目录页 {page_no} -->\n{text.strip()}")
            reason = page_drop_reason(bundle)
            if reason is not None:
                entries.append(
                    PageEntry(
                        page_no=page_no,
                        image_path="",
                        text_path="",
                        chars=chars,
                        pictures=bundle.pictures,
                        has_visual=has_visual,
                        dropped=True,
                        drop_reason=reason,
                    )
                )
                continue
            rendered = render_page_text(page_no, text, bundle.pictures, chars)
            if text_only_doc:
                text_path = store.write_page_text_only(job_id, page_no, rendered)
                entries.append(
                    PageEntry(
                        page_no=page_no,
                        image_path="",
                        text_path=str(text_path),
                        chars=chars,
                        pictures=0,
                        has_visual=False,
                    )
                )
                continue
            image = page_images.get(page_no)
            if not image:
                entries.append(
                    PageEntry(
                        page_no=page_no,
                        image_path="",
                        text_path="",
                        chars=chars,
                        pictures=bundle.pictures,
                        has_visual=has_visual,
                        dropped=True,
                        drop_reason="missing_page_image",
                    )
                )
                continue
            image_path, text_path = store.write_page(job_id, page_no, image, rendered)
            entries.append(
                PageEntry(
                    page_no=page_no,
                    image_path=str(image_path),
                    text_path=str(text_path),
                    chars=chars,
                    pictures=bundle.pictures,
                    has_visual=has_visual,
                )
            )

        catalog_path: str | None = None
        if catalog_parts:
            catalog_path = str(
                store.write_text(store.catalog_path(job_id), "\n\n".join(catalog_parts) + "\n")
            )

        kept = [entry for entry in entries if not entry.dropped]
        manifest = PageManifest(
            job_id=job_id,
            created_at=utc_now(),
            document=ManifestDocument(
                filename=filename,
                size=len(content),
                cache_key=job_id.removeprefix("prd_"),
            ),
            converter=converter_name,
            docling=converter_meta,
            page_count=page_count,
            kept_count=len(kept),
            dropped_count=len(entries) - len(kept),
            catalog_path=catalog_path,
            watermarks=watermarks,
            pages=entries,
        )
        store.save_manifest(manifest)
        if force:
            store.delete_cards(job_id)

        elapsed_s = round(time.monotonic() - started, 2)
        await emit(
            "parsed",
            detail=f"页面已拆分并完成粗清洗（{converter_name}，{elapsed_s}s）",
            page_count=manifest.page_count,
            kept=manifest.kept_count,
            dropped=manifest.dropped_count,
            watermarks=len(watermarks),
            removed_lines=sum(removed.values()),
            converter=converter_name,
            elapsed_seconds=elapsed_s,
            document_id=document.get("document_id"),
        )
        return manifest, False


def manifest_digest(manifest: PageManifest) -> str:
    """Compact one-line shape used in tool output."""
    return (
        f"{manifest.page_count} 页，保留 {manifest.kept_count} 页，"
        f"丢弃 {manifest.dropped_count} 页，水印 {len(manifest.watermarks)} 类（{manifest.converter}）"
    )
