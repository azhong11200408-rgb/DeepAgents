"""Deterministic stage 1: split a PRD into pages, clean, and write the manifest."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from typing import Any

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.schemas import (
    ManifestDocument,
    PageEntry,
    PageManifest,
)
from prd_cleaner.services.docling import DoclingPageClient, DoclingPages
from prd_cleaner.services.sanitize import (
    collect_pages,
    detect_watermarks,
    find_catalog_pages,
    page_drop_reason,
    significant_chars,
    strip_watermarks,
)
from prd_cleaner.services.storage import PrdStore, utc_now


DEFAULT_MAX_PAGES = 80
ProgressFn = Callable[[str, dict[str, Any]], Awaitable[None] | None]


def _max_pages() -> int:
    raw = os.getenv("PRD_MAX_PAGES", str(DEFAULT_MAX_PAGES)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise PrdCleanError("prd_config", "PRD_MAX_PAGES 必须是整数。", 503) from exc
    return max(value, 1)


def render_page_text(page_no: int, text: str, pictures: int, chars: int) -> str:
    header = f"<!-- PRD 第 {page_no} 页 | 图片 {pictures} 张 | 有效字符 {chars} -->"
    body = text.strip() or "（本页没有可提取的文字，请完全依据整页图判断）"
    return f"{header}\n\n{body}\n"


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
    client = client or DoclingPageClient()
    profile = {
        "version": 1,
        "images_scale": client.images_scale,
        "ocr_preset": client.ocr_preset,
        "table_mode": client.table_mode,
        "picture_description": False,
        "page_images": True,
    }
    job_id = store.job_id_for(content, profile)

    if not force:
        cached = store.read_manifest(job_id)
        if cached is not None and cached.kept_count > 0:
            return cached, True

    async def emit(stage: str, **details: Any) -> None:
        if progress is None:
            return
        result = progress(stage, details)
        if isinstance(result, Awaitable):
            await result

    await emit("converting", detail="正在调用 docling-serve：关闭图片描述，导出每页整页高清图")
    pages: DoclingPages = await client.convert(filename, content)
    if pages.page_count > _max_pages():
        raise PrdCleanError(
            "too_many_pages",
            f"文档共 {pages.page_count} 页，超过 {_max_pages()} 页上限，请按业务模块拆分后重试。",
            422,
        )

    await emit("cleaning", detail="正在擦除重复水印、丢弃空白模板页", page_count=pages.page_count)
    bundles = collect_pages(pages.json_content, pages.page_count)
    watermarks = detect_watermarks(bundles)
    removed = strip_watermarks(bundles, watermarks)
    catalog_pages = find_catalog_pages(bundles)

    entries: list[PageEntry] = []
    catalog_parts: list[str] = []
    for page_no in sorted(bundles):
        bundle = bundles[page_no]
        text = bundle.text()
        chars = significant_chars(text)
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
                    dropped=True,
                    drop_reason=reason,
                )
            )
            continue
        image = pages.page_images.get(page_no)
        if not image:
            entries.append(
                PageEntry(
                    page_no=page_no,
                    image_path="",
                    text_path="",
                    chars=chars,
                    pictures=bundle.pictures,
                    dropped=True,
                    drop_reason="missing_page_image",
                )
            )
            continue
        rendered = render_page_text(page_no, text, bundle.pictures, chars)
        image_path, text_path = store.write_page(job_id, page_no, image, rendered)
        entries.append(
            PageEntry(
                page_no=page_no,
                image_path=str(image_path),
                text_path=str(text_path),
                chars=chars,
                pictures=bundle.pictures,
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
        docling={
            "picture_description": False,
            "page_images": True,
            "images_scale": client.images_scale,
            "ocr_preset": client.ocr_preset,
            "table_mode": client.table_mode,
            "page_images_returned": len(pages.page_images),
        },
        page_count=pages.page_count,
        kept_count=len(kept),
        dropped_count=len(entries) - len(kept),
        catalog_path=catalog_path,
        watermarks=watermarks,
        pages=entries,
    )
    store.save_manifest(manifest)
    await emit(
        "parsed",
        detail="页面已拆分并完成粗清洗",
        page_count=manifest.page_count,
        kept=manifest.kept_count,
        dropped=manifest.dropped_count,
        watermarks=len(watermarks),
        removed_lines=sum(removed.values()),
        document_id=document.get("document_id"),
    )
    return manifest, False


def manifest_digest(manifest: PageManifest) -> str:
    """Compact one-line shape used in tool output."""
    return (
        f"{manifest.page_count} 页，保留 {manifest.kept_count} 页，"
        f"丢弃 {manifest.dropped_count} 页，水印 {len(manifest.watermarks)} 类"
    )