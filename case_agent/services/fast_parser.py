"""Fast local document parser for case_agent (XLSX / Image / PDF / DOCX / PPTX).

Replaces slow remote docling-serve round-trips and sequential picture descriptions
with:

* ``.xlsx``: direct local ``openpyxl`` streaming to Markdown tables (<0.1s).
* ``.png/.jpg/.webp/.bmp``: PyMuPDF JPEG compression + direct fast VLM (2–4s).
* ``.docx`` (when picture description is disabled): pure-stdlib XML extraction (<0.2s).
* ``.pdf`` / ``.docx`` / ``.pptx``: local PyMuPDF (+ optional local Office/LibreOffice
  to PDF) text/layout extraction + bounded concurrent VLM understanding ONLY on pages
  that actually contain visual content (images, diagrams, mockups, or scanned text).
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import random
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

import openpyxl
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from case_agent.errors import CaseAgentError
from case_agent.schemas import IMAGE_EXTENSIONS
from prd_cleaner.errors import PrdCleanError
from prd_cleaner.services.local_parser import (
    LocalPages,
    compress_page_image,
    convert_office_to_pdf_locally,
    parse_pdf_bytes_sync,
)
from prd_cleaner.services.sanitize import HEADING_LABELS, PageBundle


logger = logging.getLogger(__name__)

DEFAULT_VISION_CONCURRENCY = 10
DEFAULT_CASE_MAX_PAGES = 200
_MAX_XLSX_ROWS_PER_SHEET = 3_000
_MAX_XLSX_COLS_PER_SHEET = 60

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

_PAGE_VISION_SYSTEM_PROMPT = """你是资深 QA 需求文档看图分析员。请阅读这张需求文档页面截图（附有该页已提取的文字线索），输出**精炼、高密度、面向测试用例设计**的 Markdown 说明。

规则：
1. **只提取对测试有价值的视觉信息**：
   - 原型界面：页面标题、模块分区、控件/按钮/入口、字段名称与输入约束、外部箭头批注对应的「控件 → 动作 → 预期结果」。
   - 流程图/状态图/架构图：全部节点、判断分支条件、流转方向与异常路径。
   - 思维导图：完整列出各层级分支树，不要遗漏叶子节点。
   - 明确可见的异常提示、状态说明（如“暂未开发/敬请期待”）、数值阈值或明显错写。
2. **严禁废话与装饰描述**：不要描述白色背景、手机外壳、状态栏信号/时间/电量、水印、配图/头像长相、公司 Logo。
3. **不重复大段已有纯文本**：如果页面只有装饰图标/Logo 而无有效业务图示，直接只回复「无新增业务图示」。
4. 全部使用简体中文，使用简洁列表输出，禁止编造图中不存在的规则。"""

_SINGLE_IMAGE_SYSTEM_PROMPT = """你是资深 QA 需求图片分析员。用户上传了一张产品原型、流程图、脑图或需求截图，请完整、精准地提取图中所有对需求问答与测试用例设计有价值的信息，输出结构化 Markdown（简体中文）。

要求：
1. 完整提取可见标题、功能模块、按钮/控件、字段与规则、箭头批注（「控件 → 动作 → 预期」）、流程分支或脑图层级。
2. 忽略水印、手机状态栏/信号/电量等装饰噪声，不要编造图中没有的规则。
3. 若图中存在“暂未开发/敬请期待”或明显前后矛盾，如实标注出来。"""


def vision_concurrency() -> int:
    raw = os.getenv("CASE_VISION_CONCURRENCY", str(DEFAULT_VISION_CONCURRENCY)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_VISION_CONCURRENCY
    return max(1, min(16, value))


def _case_max_pages() -> int:
    raw = os.getenv("CASE_MAX_PAGES", str(DEFAULT_CASE_MAX_PAGES)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_CASE_MAX_PAGES
    return max(10, min(500, value))


def _vision_config() -> tuple[str, str | None, str]:
    model = (
        os.getenv("CASE_VISION_MODEL", "").strip()
        or os.getenv("PRD_VISION_MODEL", "").strip()
    )
    base_url = (
        os.getenv("CASE_VISION_BASE_URL", "").strip()
        or os.getenv("PRD_VISION_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or None
    )
    api_key = (
        os.getenv("CASE_VISION_API_KEY", "").strip()
        or os.getenv("PRD_VISION_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    return model, base_url, api_key


def vision_available() -> bool:
    model, _, api_key = _vision_config()
    return bool(model and api_key)


def _should_disable_thinking(model: str, base_url: str | None) -> bool:
    flag = (
        os.getenv("CASE_VISION_DISABLE_THINKING", "").strip()
        or os.getenv("PRD_VISION_DISABLE_THINKING", "auto").strip()
    ).lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    if flag in {"0", "false", "no", "off"}:
        return False
    haystack = f"{model} {base_url or ''}".lower()
    return any(hint in haystack for hint in ("qwen", "omni", "aliyuncs", "dashscope", "glm"))


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text") or "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content or "")


class VisionDescriber:
    """Fast multimodal describer with auto thinking-disable and retry backoff."""

    def __init__(self, injected_model: Any | None = None) -> None:
        self._injected = injected_model
        model, base_url, api_key = _vision_config()
        self.model_name = model
        self.base_url = base_url
        self.api_key = api_key
        self._disable_thinking = _should_disable_thinking(model, base_url)
        self._cached_llm: Any | None = None

    def _get_llm(self) -> Any:
        if self._injected is not None:
            return self._injected
        if self._cached_llm is None:
            if not (self.model_name and self.api_key):
                raise CaseAgentError(
                    "vision_config",
                    "未配置多模态视觉模型（PRD_VISION_MODEL / PRD_VISION_API_KEY）。",
                    503,
                )
            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "temperature": 0,
                "timeout": 90,
                "max_retries": 0,
                "max_tokens": 1536,
                "api_key": self.api_key,
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            if self._disable_thinking:
                kwargs["extra_body"] = {"enable_thinking": False}
            self._cached_llm = ChatOpenAI(**kwargs)
        return self._cached_llm

    async def describe(
        self,
        image_bytes: bytes,
        *,
        system_prompt: str,
        user_text: str,
    ) -> str:
        compressed = compress_page_image(image_bytes)
        mime = "image/jpeg" if compressed.startswith(b"\xff\xd8\xff") else "image/png"
        b64 = base64.b64encode(compressed).decode("ascii")
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ]
            ),
        ]
        delays = (1.5, 3.5, 6.0)
        for attempt in range(len(delays) + 1):
            try:
                resp = await self._get_llm().ainvoke(messages, config={"tags": ["nostream"]})
                return _content_to_text(getattr(resp, "content", resp)).strip()
            except BadRequestError as exc:
                msg = str(exc).lower()
                if self._disable_thinking and ("enable_thinking" in msg or "extra" in msg or "unknown" in msg):
                    logger.info("Vision provider rejected enable_thinking; retrying without it.")
                    self._disable_thinking = False
                    self._cached_llm = None
                    continue
                raise
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                if attempt >= len(delays):
                    raise
                sleep_for = delays[attempt] + random.uniform(0.0, 0.5)
                logger.warning(
                    "Vision describe transient error (%s), retrying in %.1fs",
                    type(exc).__name__,
                    sleep_for,
                )
                await asyncio.sleep(sleep_for)
        raise RuntimeError("unreachable")


# --------------------------------------------------------------------------- #
# 1. Local XLSX -> Markdown tables via openpyxl
# --------------------------------------------------------------------------- #
def _md_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>").strip()


def parse_xlsx_bytes_sync(content: bytes) -> str:
    """Convert all non-empty worksheets of an XLSX file into Markdown tables."""
    try:
        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    except Exception as exc:
        raise CaseAgentError("invalid_file", f"Excel 文件无法解析：{exc}", 422) from exc

    sections: list[str] = []
    try:
        for title in wb.sheetnames:
            sheet = wb[title]
            rows: list[list[str]] = []
            max_cols = 0
            for row_idx, raw_row in enumerate(sheet.iter_rows(values_only=True)):
                if row_idx >= _MAX_XLSX_ROWS_PER_SHEET:
                    break
                cells = [_md_cell(cell) for cell in raw_row[:_MAX_XLSX_COLS_PER_SHEET]]
                while cells and not cells[-1]:
                    cells.pop()
                if not cells or not any(cells):
                    continue
                max_cols = max(max_cols, len(cells))
                rows.append(cells)
            if not rows or max_cols == 0:
                continue
            padded = [row + [""] * (max_cols - len(row)) for row in rows]
            header = padded[0]
            lines = [
                f"## 工作表：{title}",
                "",
                "| " + " | ".join(header) + " |",
                "| " + " | ".join("---" for _ in range(max_cols)) + " |",
            ]
            for row in padded[1:]:
                lines.append("| " + " | ".join(row) + " |")
            sections.append("\n".join(lines))
    finally:
        wb.close()

    markdown = "\n\n".join(sections).strip()
    if not markdown:
        raise CaseAgentError("empty_document", "Excel 文件中没有可读文本。", 422)
    return markdown


# --------------------------------------------------------------------------- #
# 2. Pure-XML DOCX fast extraction (used when picture description is disabled)
# --------------------------------------------------------------------------- #
def _para_text(elem: ET.Element) -> str:
    parts: list[str] = []
    for node in elem.iter():
        if node.tag == f"{_W_NS}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W_NS}tab":
            parts.append("\t")
        elif node.tag in {f"{_W_NS}br", f"{_W_NS}cr"}:
            parts.append("\n")
    return "".join(parts).strip()


def _heading_level(p_elem: ET.Element) -> int:
    ppr = p_elem.find(f"{_W_NS}pPr")
    if ppr is None:
        return 0
    pstyle = ppr.find(f"{_W_NS}pStyle")
    if pstyle is None:
        return 0
    val = (pstyle.attrib.get(f"{_W_NS}val") or "").strip().lower()
    for lvl in range(1, 7):
        if val in {f"heading{lvl}", f"heading {lvl}", f"标题 {lvl}", f"标题{lvl}", str(lvl)}:
            return lvl
    if val in {"title", "标题"}:
        return 1
    return 0


def _table_markdown(tbl_elem: ET.Element) -> str:
    rows: list[list[str]] = []
    max_cols = 0
    for tr in tbl_elem.findall(f"{_W_NS}tr"):
        row_cells: list[str] = []
        for tc in tr.findall(f"{_W_NS}tc"):
            cell_lines = [_para_text(p) for p in tc.findall(f".//{_W_NS}p")]
            cell_text = "<br>".join(line for line in cell_lines if line)
            row_cells.append(_md_cell(cell_text))
        if any(row_cells):
            max_cols = max(max_cols, len(row_cells))
            rows.append(row_cells)
    if not rows or max_cols == 0:
        return ""
    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join("---" for _ in range(max_cols)) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def parse_docx_text_only_sync(content: bytes) -> str:
    """Extract headings, paragraphs, textboxes and tables directly from DOCX XML (<0.2s)."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except Exception as exc:
        raise CaseAgentError("invalid_file", f"DOCX 文件无法解析：{exc}", 422) from exc

    root = ET.fromstring(xml_bytes)
    body = root.find(f"{_W_NS}body")
    if body is None:
        raise CaseAgentError("empty_document", "DOCX 文档缺少正文。", 422)

    blocks: list[str] = []
    for child in body:
        if child.tag == f"{_W_NS}p":
            # Direct paragraph text (excluding nested textbox paragraphs to avoid duplicates).
            text = _para_text(child)
            if not text:
                continue
            lvl = _heading_level(child)
            if lvl > 0:
                blocks.append(f"{'#' * lvl} {text}")
            else:
                blocks.append(text)
        elif child.tag == f"{_W_NS}tbl":
            md_table = _table_markdown(child)
            if md_table:
                blocks.append(md_table)

    markdown = "\n\n".join(blocks).strip()
    if not markdown:
        raise CaseAgentError("empty_document", "DOCX 文档中没有可读文本。", 422)
    return markdown


# --------------------------------------------------------------------------- #
# 3. PDF / Office local extraction + concurrent VLM for visual pages only
# --------------------------------------------------------------------------- #
def _bundle_to_markdown(bundle: PageBundle) -> str:
    parts: list[str] = []
    for block in bundle.blocks:
        text = block.text.strip()
        if not text:
            continue
        if block.label == "title":
            parts.append(f"# {text}")
        elif block.label in HEADING_LABELS:
            parts.append(f"## {text}")
        else:
            parts.append(text)
    return "\n\n".join(parts).strip()


def _is_noop_description(text: str) -> bool:
    compact = text.strip().strip("。.")
    return not compact or compact in {"无新增业务图示", "无业务图示", "无新增图示", "无"}


async def _describe_visual_pages(
    local_pages: LocalPages,
    *,
    filename: str,
    describer: VisionDescriber,
    concurrency: int,
    progress: Callable[[dict], None] | None,
) -> dict[int, str]:
    visual_page_nos = sorted(
        page_no
        for page_no, is_vis in local_pages.page_visuals.items()
        if is_vis and page_no in local_pages.page_images
    )
    total = len(visual_page_nos)
    if total == 0:
        return {}

    started_at = time.monotonic()
    completed = 0
    descriptions: dict[int, str] = {}
    semaphore = asyncio.Semaphore(max(1, concurrency))

    def report(detail: str) -> None:
        if progress is not None:
            progress(
                {
                    "stage": "understanding",
                    "detail": detail,
                    "elapsed_seconds": int(time.monotonic() - started_at),
                }
            )

    report(
        f"共 {local_pages.page_count} 页（{total} 页含图/流程图，{local_pages.page_count - total} 页纯文跳过看图），"
        f"启动 {min(concurrency, total)} 路并发视觉理解…"
    )

    async def worker(page_no: int) -> None:
        nonlocal completed
        bundle = local_pages.bundles[page_no]
        page_text = bundle.text()[:2500]
        user_text = (
            f"文档：《{filename}》第 {page_no}/{local_pages.page_count} 页。\n"
            f"本页已提取文字（无需复述）：\n{page_text or '（无文本，请完全看图提取）'}"
        )
        async with semaphore:
            try:
                desc = await describer.describe(
                    local_pages.page_images[page_no],
                    system_prompt=_PAGE_VISION_SYSTEM_PROMPT,
                    user_text=user_text,
                )
                if not _is_noop_description(desc):
                    descriptions[page_no] = desc
            except Exception as exc:
                logger.warning("Page %d visual understanding skipped due to error: %s", page_no, type(exc).__name__)
        completed += 1
        report(f"正在并发理解含图页面（{completed}/{total}）")

    await asyncio.gather(*(worker(page_no) for page_no in visual_page_nos))
    return descriptions


def _assemble_pages_markdown(
    local_pages: LocalPages,
    descriptions: dict[int, str],
) -> str:
    sections: list[str] = []
    for page_no in sorted(local_pages.bundles):
        bundle = local_pages.bundles[page_no]
        body = _bundle_to_markdown(bundle)
        desc = descriptions.get(page_no, "").strip()
        if not body and not desc:
            continue
        page_parts = [f"<!-- 第 {page_no} 页 -->"]
        if body:
            page_parts.append(body)
        if desc:
            page_parts.append(f"### 第 {page_no} 页图示与界面说明\n\n{desc}")
        sections.append("\n\n".join(page_parts))
    return "\n\n".join(sections).strip()


async def try_parse_locally(
    filename: str,
    content: bytes,
    *,
    do_picture_description: bool,
    progress: Callable[[dict], None] | None = None,
    describer: VisionDescriber | None = None,
) -> str | None:
    """Attempt fast local conversion to Markdown; return ``None`` to fall back to Docling."""
    extension = PurePosixPath(filename).suffix.lower()

    def report(stage: str, detail: str, elapsed: int = 0) -> None:
        if progress is not None:
            progress({"stage": stage, "detail": detail, "elapsed_seconds": elapsed})

    # 1. Excel: always local via openpyxl (<0.1s).
    if extension == ".xlsx":
        report("parsing", "正在本地解析 Excel 工作表（openpyxl）")
        return await asyncio.to_thread(parse_xlsx_bytes_sync, content)

    # 2. Single uploaded image: direct fast VLM when configured.
    if extension in IMAGE_EXTENSIONS:
        active_describer = describer or (VisionDescriber() if vision_available() else None)
        if active_describer is None:
            return None
        t0 = time.monotonic()
        report("understanding", "正在通过多模态视觉模型直连解析图片")
        text = await active_describer.describe(
            content,
            system_prompt=_SINGLE_IMAGE_SYSTEM_PROMPT,
            user_text=f"图片文件名：《{filename}》。请提取图中全部与测试/需求相关的结构化内容：",
        )
        if not text:
            raise CaseAgentError("empty_document", "图片中未识别出有效需求内容。", 422)
        report("understanding", f"图片理解完成（{time.monotonic() - t0:.1f}s）", int(time.monotonic() - t0))
        return text

    # 3. DOCX with picture description disabled: pure XML (<0.2s), no Office startup needed.
    if extension == ".docx" and not do_picture_description:
        report("parsing", "正在本地直解 DOCX 正文与表格（纯文本极速模式）")
        return await asyncio.to_thread(parse_docx_text_only_sync, content)

    # 4. PDF / DOCX / PPTX via local PyMuPDF (+ local Office-to-PDF) + concurrent VLM for visual pages.
    if extension not in {".pdf", ".docx", ".pptx"}:
        return None

    active_describer: VisionDescriber | None = None
    if do_picture_description:
        active_describer = describer or (VisionDescriber() if vision_available() else None)
        if active_describer is None:
            # No local vision model configured -> fall back to remote docling-serve.
            return None

    t0 = time.monotonic()
    max_pages = _case_max_pages()
    try:
        if extension == ".pdf":
            report("parsing", "正在本地极速提取 PDF 文本与页面视觉分布（PyMuPDF）")
            local_pages = await asyncio.to_thread(
                parse_pdf_bytes_sync,
                content,
                max_pages=max_pages,
                converter_name="pymupdf",
                render_text_only_pages=False,
            )
        else:
            report("parsing", "正在本地转换 Office 文档并提取页面结构")
            converted = await convert_office_to_pdf_locally(filename, content)
            if converted is None:
                return None
            pdf_bytes, engine_name = converted
            local_pages = await asyncio.to_thread(
                parse_pdf_bytes_sync,
                pdf_bytes,
                max_pages=max_pages,
                converter_name=engine_name,
                render_text_only_pages=False,
            )
    except PrdCleanError as exc:
        if exc.code == "too_many_pages":
            raise CaseAgentError("document_too_large", exc.message, 413) from exc
        logger.warning("Local PDF/Office split failed (%s), falling back to Docling: %s", exc.code, exc.message)
        return None

    parse_elapsed = int(time.monotonic() - t0)
    descriptions: dict[int, str] = {}
    if do_picture_description and active_describer is not None:
        descriptions = await _describe_visual_pages(
            local_pages,
            filename=filename,
            describer=active_describer,
            concurrency=vision_concurrency(),
            progress=progress,
        )
    else:
        report("parsing", f"本地文档解析完成（{local_pages.page_count} 页，{parse_elapsed}s）", parse_elapsed)

    markdown = _assemble_pages_markdown(local_pages, descriptions)
    if not markdown:
        raise CaseAgentError("empty_document", "解析结果中没有可读文本。", 422)
    return markdown
