"""Fast local document splitter powered by PyMuPDF + optional Office-to-PDF conversion.

Converts PDF directly in 1–5s (vs. 3–10 minutes on remote docling-serve), detects
visual complexity per page so pure-text pages can take the fast text lane, and
compresses full-page renders into crisp 4:4:4-like high-quality JPEGs.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.services.sanitize import (
    Block,
    PageBundle,
    detect_watermarks,
    page_drop_reason,
    significant_chars,
    strip_watermarks,
)


logger = logging.getLogger(__name__)

DEFAULT_RENDER_DPI = 150
DEFAULT_MAX_IMAGE_EDGE = 2048
DEFAULT_JPEG_QUALITY = 88
DEFAULT_OFFICE_TIMEOUT = 120
DEFAULT_TEXT_PAGE_CHARS = 3_500

# Office COM (Word/PowerPoint) on Windows prefers serialized single-instance execution.
_office_lock: asyncio.Lock | None = None


def _get_office_lock() -> asyncio.Lock:
    global _office_lock
    if _office_lock is None:
        _office_lock = asyncio.Lock()
    return _office_lock


@dataclass
class LocalPages:
    """Output of local splitting, already watermark-stripped and ready for manifest."""

    bundles: dict[int, PageBundle]
    page_images: dict[int, bytes] = field(default_factory=dict)
    page_visuals: dict[int, bool] = field(default_factory=dict)
    page_count: int = 0
    converter: str = "pymupdf"
    meta: dict[str, Any] = field(default_factory=dict)


def render_dpi() -> int:
    raw = os.getenv("PRD_RENDER_DPI", str(DEFAULT_RENDER_DPI)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_RENDER_DPI
    return max(96, min(240, value))


def max_image_edge() -> int:
    raw = os.getenv("PRD_MAX_IMAGE_EDGE", str(DEFAULT_MAX_IMAGE_EDGE)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_IMAGE_EDGE
    return max(1024, min(3200, value))


def jpeg_quality() -> int:
    raw = os.getenv("PRD_JPEG_QUALITY", str(DEFAULT_JPEG_QUALITY)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_JPEG_QUALITY
    return max(70, min(95, value))


def compress_page_image(
    data: bytes,
    *,
    max_edge: int | None = None,
    quality: int | None = None,
) -> bytes:
    """Re-encode a large PNG/image into a bounded high-quality JPEG via PyMuPDF."""
    if not data:
        return data
    edge_limit = max_edge or max_image_edge()
    jpg_q = quality or jpeg_quality()
    if data.startswith(b"\xff\xd8\xff") and len(data) <= 450_000:
        return data
    try:
        pix = pymupdf.Pixmap(data)
        if pix.alpha or pix.n > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        longest = max(pix.width, pix.height)
        if longest > edge_limit:
            scale = edge_limit / longest
            target_w = max(1, int(round(pix.width * scale)))
            target_h = max(1, int(round(pix.height * scale)))
            # Use an in-memory 1-page PDF to resample cleanly with MuPDF.
            with pymupdf.open() as tmp:
                page = tmp.new_page(width=target_w, height=target_h)
                page.insert_image(pymupdf.Rect(0, 0, target_w, target_h), stream=data)
                pix = page.get_pixmap(dpi=72, alpha=False)
        compressed = pix.tobytes("jpeg", jpg_quality=jpg_q)
        return compressed if len(compressed) < len(data) else data
    except Exception:
        return data


def _extract_page_blocks(page: pymupdf.Page, page_no: int, body_font_size: float) -> list[Block]:
    """Extract text blocks in reading order with basic heading detection."""
    blocks: list[Block] = []
    raw_dict = page.get_text("dict", sort=True)
    for raw_block in raw_dict.get("blocks") or []:
        if raw_block.get("type") != 0:  # 0 = text block
            continue
        lines_text: list[str] = []
        span_sizes: list[float] = []
        bold_chars = 0
        total_chars = 0
        for line in raw_block.get("lines") or []:
            spans = line.get("spans") or []
            line_parts: list[str] = []
            for span in spans:
                text = str(span.get("text") or "")
                if not text:
                    continue
                line_parts.append(text)
                stripped = text.strip()
                if stripped:
                    size = float(span.get("size") or 0.0)
                    if size > 0:
                        span_sizes.append(size)
                    flags = int(span.get("flags") or 0)
                    total_chars += len(stripped)
                    if flags & 16:  # bold flag in MuPDF
                        bold_chars += len(stripped)
            joined_line = "".join(line_parts).rstrip()
            if joined_line.strip():
                lines_text.append(joined_line)
        text = "\n".join(lines_text).strip()
        if not text:
            continue
        avg_size = statistics.fmean(span_sizes) if span_sizes else body_font_size
        is_short = len(text) <= 80 and len(lines_text) <= 2
        is_large = body_font_size > 0 and avg_size >= body_font_size * 1.22
        is_bold_heading = (
            body_font_size > 0
            and avg_size >= body_font_size * 1.05
            and total_chars > 0
            and (bold_chars / total_chars) >= 0.8
            and len(text) <= 45
            and len(lines_text) == 1
        )
        if page_no == 1 and body_font_size > 0 and avg_size >= body_font_size * 1.45 and is_short:
            label = "title"
        elif is_short and (is_large or is_bold_heading):
            label = "section_header"
        else:
            label = "text"
        blocks.append(Block(kind="text", text=text, page_no=page_no, label=label))
    return blocks


def _estimate_body_font_size(pdf: pymupdf.Document) -> float:
    """Estimate typical body font size from a sample of pages."""
    sample_sizes: list[float] = []
    step = max(1, len(pdf) // 12)
    for idx in range(0, len(pdf), step):
        raw_dict = pdf[idx].get_text("dict")
        for block in raw_dict.get("blocks") or []:
            if block.get("type") != 0:
                continue
            for line in block.get("lines") or []:
                for span in line.get("spans") or []:
                    text = str(span.get("text") or "").strip()
                    size = float(span.get("size") or 0.0)
                    if len(text) >= 4 and 6.0 <= size <= 24.0:
                        sample_sizes.append(round(size, 1))
        if len(sample_sizes) >= 400:
            break
    if not sample_sizes:
        return 10.5
    return float(statistics.median(sample_sizes))


def _count_non_grid_drawings(page: pymupdf.Page) -> tuple[int, int]:
    """Return ``(total_drawings, non_grid_primitives)`` to spot diagrams/arrows/mockups.

    Counts non-axis-aligned primitives (curves, diagonals, complex polygons) across
    all drawing objects so merged multi-segment PDF vector paths are still detected.
    """
    drawings = page.get_drawings()
    total = len(drawings)
    if total == 0:
        return 0, 0
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    non_grid = 0
    for drawing in drawings:
        items = drawing.get("items") or []
        if not items:
            continue
        found_in_drawing = 0
        for item in items:
            op = item[0]
            if op in {"c", "qu"}:
                found_in_drawing += 1
            elif op == "l" and len(item) >= 3:
                p1, p2 = item[1], item[2]
                dx = abs(float(p2.x) - float(p1.x))
                dy = abs(float(p2.y) - float(p1.y))
                if dx > 2.5 and dy > 2.5:
                    found_in_drawing += 1
        if found_in_drawing:
            non_grid += found_in_drawing
            continue
        # Multi-segment paths beyond simple 4-edge rectangles often indicate icons or diagrams.
        if len(items) > 4:
            rect = drawing.get("rect")
            if rect is not None:
                area_ratio = abs(float(rect.width * rect.height)) / page_area
                if area_ratio < 0.85:
                    non_grid += 1
    return total, non_grid


def _detect_repeated_xrefs(
    per_page_xrefs: dict[int, set[int]],
    page_count: int,
) -> set[int]:
    """Image/XObject xrefs repeated across >=60% of pages (>=3 pages) are headers/logos/watermarks."""
    if page_count < 3:
        return set()
    counts: dict[int, int] = {}
    for xrefs in per_page_xrefs.values():
        for xref in xrefs:
            counts[xref] = counts.get(xref, 0) + 1
    threshold = max(3, math.ceil(page_count * 0.6))
    return {xref for xref, count in counts.items() if count >= threshold}


def _render_page_jpeg(page: pymupdf.Page, dpi: int, edge_limit: int, quality: int) -> bytes:
    rect = page.rect
    zoom = dpi / 72.0
    longest = max(float(rect.width), float(rect.height))
    if longest > 0 and longest * zoom > edge_limit:
        zoom = edge_limit / longest
    matrix = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return pix.tobytes("jpeg", jpg_quality=quality)


def parse_pdf_bytes_sync(
    content: bytes,
    *,
    max_pages: int,
    dpi: int | None = None,
    edge_limit: int | None = None,
    quality: int | None = None,
    converter_name: str = "pymupdf",
    render_text_only_pages: bool = True,
) -> LocalPages:
    """Synchronously split a PDF into cleaned bundles + compressed full-page JPEGs."""
    if not content:
        raise PrdCleanError("empty_file", "文件内容为空。", 400)
    target_dpi = dpi or render_dpi()
    target_edge = edge_limit or max_image_edge()
    target_quality = quality or jpeg_quality()

    try:
        pdf_doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise PrdCleanError("local_pdf_failed", f"无法解析 PDF 文件：{exc}", 422) from exc

    with pdf_doc as pdf:
        page_count = len(pdf)
        if page_count == 0:
            raise PrdCleanError("empty_file", "PDF 文件不包含任何页面。", 422)
        if page_count > max_pages:
            raise PrdCleanError(
                "too_many_pages",
                f"文档共 {page_count} 页，超过 {max_pages} 页上限，请按业务模块拆分后重试。",
                422,
            )

        body_font_size = _estimate_body_font_size(pdf)

        # Pass 1: collect xrefs across pages to filter out repeating header/footer logos & watermarks.
        page_img_xrefs: dict[int, set[int]] = {}
        page_xobj_xrefs: dict[int, set[int]] = {}
        for page_no in range(1, page_count + 1):
            page = pdf[page_no - 1]
            img_set: set[int] = set()
            for info in page.get_images(full=True):
                xref = int(info[0])
                width = int(info[2]) if len(info) > 2 else 0
                height = int(info[3]) if len(info) > 3 else 0
                if max(width, height) >= 24:
                    img_set.add(xref)
            page_img_xrefs[page_no] = img_set
            page_xobj_xrefs[page_no] = {int(info[0]) for info in page.get_xobjects() if info}

        repeated_img_xrefs = _detect_repeated_xrefs(page_img_xrefs, page_count)
        repeated_xobj_xrefs = _detect_repeated_xrefs(page_xobj_xrefs, page_count)

        # Pass 2: extract blocks + visual complexity signals.
        bundles: dict[int, PageBundle] = {}
        visual_signals: dict[int, tuple[int, int, int, int, bool]] = {}
        for page_no in range(1, page_count + 1):
            page = pdf[page_no - 1]
            blocks = _extract_page_blocks(page, page_no, body_font_size)
            content_imgs = len(page_img_xrefs[page_no] - repeated_img_xrefs)
            content_xobjs = len(page_xobj_xrefs[page_no] - repeated_xobj_xrefs)
            total_drawings, non_grid_drawings = _count_non_grid_drawings(page)

            # Treat pages with significant non-grid diagrams as carrying visual picture content
            # so blank-page rules won't drop diagram-only vector pages.
            effective_pictures = content_imgs + (1 if non_grid_drawings >= 3 else 0)
            bundle = PageBundle(page_no=page_no, blocks=blocks, pictures=effective_pictures)
            bundles[page_no] = bundle
            raw_text = bundle.text()
            has_garbled = "\ufffd" in raw_text
            visual_signals[page_no] = (
                content_imgs,
                content_xobjs,
                total_drawings,
                non_grid_drawings,
                has_garbled,
            )

        # Run watermark detection & drop check BEFORE rendering images, so dropped pages skip rendering.
        watermarks = detect_watermarks(bundles)
        removed = strip_watermarks(bundles, watermarks)

        page_images: dict[int, bytes] = {}
        page_visuals: dict[int, bool] = {}
        visual_count = 0
        text_only_count = 0

        for page_no in range(1, page_count + 1):
            bundle = bundles[page_no]
            text = bundle.text()
            chars = significant_chars(text)
            content_imgs, content_xobjs, total_drawings, non_grid_drawings, has_garbled = visual_signals[page_no]

            # Conservative visual routing: only pure text/axis-aligned table pages take the text fast path.
            # Pure horizontal/vertical table borders have non_grid_drawings == 0 regardless of total count.
            has_visual = (
                content_imgs > 0
                or content_xobjs > 0
                or non_grid_drawings >= 2
                or chars < 20
                or has_garbled
            )
            page_visuals[page_no] = has_visual

            if page_drop_reason(bundle) is not None:
                continue

            if has_visual:
                visual_count += 1
            else:
                text_only_count += 1

            if has_visual or render_text_only_pages:
                page_images[page_no] = _render_page_jpeg(
                    pdf[page_no - 1], target_dpi, target_edge, target_quality
                )

    return LocalPages(
        bundles=bundles,
        page_images=page_images,
        page_visuals=page_visuals,
        page_count=page_count,
        converter=converter_name,
        meta={
            "render_dpi": target_dpi,
            "max_image_edge": target_edge,
            "jpeg_quality": target_quality,
            "visual_pages": visual_count,
            "text_only_pages": text_only_count,
            "repeated_image_xrefs": len(repeated_img_xrefs),
            "watermarks_pre_stripped": True,
            "watermarks": watermarks,
            "removed_lines": removed,
        },
    )


def parse_text_bytes_sync(content: bytes, *, max_pages: int) -> LocalPages:
    """Split a Markdown / TXT PRD into logical pages by headings or bounded chunks."""
    try:
        encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        raw = content.decode(encoding)
    except UnicodeError as exc:
        raise PrdCleanError("text_encoding", "文本文件请使用 UTF-8 或带 BOM 的 UTF-16 编码。", 422) from exc
    raw = raw.replace("\r\n", "\n").strip()
    if not raw or "\x00" in raw:
        raise PrdCleanError("empty_file", "文本文件中没有可用正文。", 422)

    # Split by top-level or second-level markdown headings when present.
    sections = re.split(r"(?m)(?=^#{1,2}\s+)", raw)
    chunks: list[str] = []
    current = ""
    for part in sections:
        part = part.strip()
        if not part:
            continue
        if len(part) > DEFAULT_TEXT_PAGE_CHARS:
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(part), DEFAULT_TEXT_PAGE_CHARS):
                piece = part[start : start + DEFAULT_TEXT_PAGE_CHARS].strip()
                if piece:
                    chunks.append(piece)
            continue
        if current and len(current) + len(part) + 2 > DEFAULT_TEXT_PAGE_CHARS:
            chunks.append(current)
            current = part
        else:
            current = f"{current}\n\n{part}".strip() if current else part
    if current:
        chunks.append(current)

    if len(chunks) > max_pages:
        raise PrdCleanError(
            "too_many_pages",
            f"文本文档切分为 {len(chunks)} 页，超过 {max_pages} 页上限，请拆分后重试。",
            422,
        )

    bundles: dict[int, PageBundle] = {}
    page_visuals: dict[int, bool] = {}
    for page_no, chunk in enumerate(chunks, 1):
        blocks: list[Block] = []
        body_lines: list[str] = []

        def flush_body() -> None:
            if body_lines:
                text = "\n".join(body_lines).strip()
                if text:
                    blocks.append(Block(kind="text", text=text, page_no=page_no, label="text"))
                body_lines.clear()

        for line in chunk.splitlines():
            stripped = line.strip()
            if not stripped:
                flush_body()
                continue
            if re.match(r"^#{1,6}\s+", stripped):
                flush_body()
                blocks.append(Block(kind="text", text=stripped, page_no=page_no, label="section_header"))
            else:
                body_lines.append(line.rstrip())
        flush_body()
        bundles[page_no] = PageBundle(page_no=page_no, blocks=blocks, pictures=0)
        page_visuals[page_no] = False

    watermarks = detect_watermarks(bundles)
    removed = strip_watermarks(bundles, watermarks)
    return LocalPages(
        bundles=bundles,
        page_images={},
        page_visuals=page_visuals,
        page_count=len(chunks),
        converter="local_text",
        meta={
            "visual_pages": 0,
            "text_only_pages": len(chunks),
            "watermarks_pre_stripped": True,
            "watermarks": watermarks,
            "removed_lines": removed,
        },
    )


def _find_libreoffice() -> str | None:
    for cmd in ("soffice", "libreoffice"):
        found = shutil.which(cmd)
        if found:
            return found
    if sys.platform == "win32":
        for candidate in (
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ):
            if Path(candidate).is_file():
                return candidate
    return None


def _has_windows_office(suffix: str) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg  # noqa: PLC0415
    except ImportError:
        return False
    exe = "WINWORD.EXE" if suffix == ".docx" else "POWERPNT.EXE" if suffix == ".pptx" else ""
    if not exe:
        return False
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(root, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}") as key:
                value, _ = winreg.QueryValueEx(key, None)
                if value and Path(value).is_file():
                    return True
        except OSError:
            continue
    return False


_WORD_COM_SCRIPT = r"""
import sys, pathlib, pythoncom, win32com.client
src, dst = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
pythoncom.CoInitialize()
app = None
doc = None
try:
    app = win32com.client.DispatchEx("Word.Application")
    app.Visible = False
    app.DisplayAlerts = 0
    doc = app.Documents.Open(str(src), ConfirmConversions=False, ReadOnly=True, AddToRecentFiles=False)
    doc.ExportAsFixedFormat(str(dst), 17)
finally:
    if doc is not None:
        try:
            doc.Close(False)
        except Exception:
            pass
    if app is not None:
        try:
            app.Quit()
        except Exception:
            pass
    pythoncom.CoUninitialize()
"""

_PPT_COM_SCRIPT = r"""
import sys, pathlib, pythoncom, win32com.client
src, dst = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
pythoncom.CoInitialize()
app = None
pres = None
try:
    app = win32com.client.DispatchEx("PowerPoint.Application")
    pres = app.Presentations.Open(str(src), ReadOnly=True, Untitled=False, WithWindow=False)
    pres.SaveAs(str(dst), 32)
finally:
    if pres is not None:
        try:
            pres.Close()
        except Exception:
            pass
    if app is not None:
        try:
            app.Quit()
        except Exception:
            pass
    pythoncom.CoUninitialize()
"""


async def _run_subprocess(args: list[str], timeout: float) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        raise
    return proc.returncode or 0, stdout, stderr


async def convert_office_to_pdf_locally(
    filename: str,
    content: bytes,
    *,
    timeout: float = DEFAULT_OFFICE_TIMEOUT,
) -> tuple[bytes, str] | None:
    """Convert .docx / .pptx to PDF locally via LibreOffice or MS Office COM subprocess.

    Returns ``(pdf_bytes, engine_name)`` on success, or ``None`` if no local converter
    is available so caller can fall back cleanly to docling-serve.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in {".docx", ".pptx"}:
        return None

    soffice = _find_libreoffice()
    use_windows_com = _has_windows_office(suffix)
    if not soffice and not use_windows_com:
        return None

    async with _get_office_lock():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            src_path = tmp_path / f"input{suffix}"
            dst_path = tmp_path / "input.pdf"
            src_path.write_bytes(content)

            # Prefer MS Word/PowerPoint COM on Windows for exact Chinese typography & diagrams;
            # fall back to LibreOffice (or prefer LibreOffice on non-Windows).
            attempts: list[tuple[str, list[str]]] = []
            if use_windows_com:
                script = _WORD_COM_SCRIPT if suffix == ".docx" else _PPT_COM_SCRIPT
                attempts.append(
                    (
                        "office_com+pymupdf",
                        [sys.executable, "-c", script, str(src_path), str(dst_path)],
                    )
                )
            if soffice:
                attempts.append(
                    (
                        "libreoffice+pymupdf",
                        [
                            soffice,
                            "--headless",
                            "--nologo",
                            "--nofirststartwizard",
                            "--convert-to",
                            "pdf",
                            "--outdir",
                            str(tmp_path),
                            str(src_path),
                        ],
                    )
                )

            for engine_name, cmd in attempts:
                try:
                    code, _, stderr = await _run_subprocess(cmd, timeout=timeout)
                except TimeoutError:
                    logger.warning("Local Office conversion timed out (%s, %.0fs)", engine_name, timeout)
                    continue
                except OSError as exc:
                    logger.warning("Local Office conversion failed to start (%s): %s", engine_name, exc)
                    continue
                if code == 0 and dst_path.is_file() and dst_path.stat().st_size > 0:
                    return dst_path.read_bytes(), engine_name
                logger.warning(
                    "Local Office conversion exited %d (%s): %s",
                    code,
                    engine_name,
                    stderr.decode("utf-8", errors="ignore")[:300],
                )
    return None


async def parse_document_locally(
    filename: str,
    content: bytes,
    *,
    max_pages: int,
) -> LocalPages | None:
    """Try fast local parsing for PDF, Markdown/TXT, and Office (.docx/.pptx).

    Returns ``None`` when the format cannot be handled locally and should fall back
    to docling-serve.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in {".md", ".txt"}:
        return await asyncio.to_thread(parse_text_bytes_sync, content, max_pages=max_pages)
    if suffix == ".pdf":
        return await asyncio.to_thread(
            parse_pdf_bytes_sync,
            content,
            max_pages=max_pages,
            converter_name="pymupdf",
        )
    if suffix in {".docx", ".pptx"}:
        converted = await convert_office_to_pdf_locally(filename, content)
        if converted is None:
            return None
        pdf_bytes, engine_name = converted
        return await asyncio.to_thread(
            parse_pdf_bytes_sync,
            pdf_bytes,
            max_pages=max_pages,
            converter_name=engine_name,
        )
    return None
