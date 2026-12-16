"""Tools for the PRD cleaning pipeline.

``parse_prd`` is the coordinator's only domain tool: it splits pages and returns
paths, never page content. The extractor gets ``read_page_text``; the auditor
gets read/save tools. All heavy payloads stay on disk.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.config import get_stream_writer
from pydantic import Field

from case_agent.services.storage import DocumentStore
from prd_cleaner.errors import PrdCleanError
from prd_cleaner.schemas import (
    MAX_PAGE_TEXT_CHARS,
    CleanPRD,
    CleanPRDSource,
    PageManifest,
)
from prd_cleaner.services.pipeline import prepare_job
from prd_cleaner.services.storage import PrdStore, utc_now


logger = logging.getLogger(__name__)
prd_store = PrdStore()
document_store = DocumentStore()
MAX_AUDIT_PAYLOAD_CHARS = 200_000
MAX_ISSUES_CHARS = 60_000


def _writer():
    try:
        return get_stream_writer()
    except (RuntimeError, KeyError):
        return lambda _: None


def _report(writer, tool_call_id: str, stage: str, **details: Any) -> None:
    writer({"type": "prd_clean_progress", "tool_call_id": tool_call_id, "stage": stage, **details})


def _vision_warning() -> str:
    if os.getenv("PRD_VISION_MODEL", "").strip() and (
        os.getenv("PRD_VISION_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    ):
        return ""
    return (
        "\n注意：未配置 PRD_VISION_MODEL / PRD_VISION_API_KEY，看图子智能体将无法运行。"
        "请先在 .env 中补齐视觉模型配置，再派发 page_extractor。\n"
    )


def _page_lines(manifest: PageManifest) -> list[str]:
    lines = []
    for page in manifest.pages:
        if page.dropped:
            continue
        lines.append(
            f"page_no={page.page_no} | image_path={page.image_path} | text_path={page.text_path}"
        )
    return lines


def _manifest_brief(manifest: PageManifest, reused: bool) -> str:
    dropped = [page for page in manifest.pages if page.dropped]
    dropped_text = (
        "、".join(f"p{page.page_no}({page.drop_reason})" for page in dropped) or "无"
    )
    watermark_text = (
        "、".join(f"「{hit.text}」({hit.pages} 页)" for hit in manifest.watermarks) or "未发现"
    )
    lines = [
        f"页面清单已生成（{'复用缓存' if reused else '本次新解析'}）。",
        f"job_id: {manifest.job_id}",
        f"文档: {manifest.document.filename}｜共 {manifest.page_count} 页｜保留 {manifest.kept_count} 页｜丢弃 {manifest.dropped_count} 页",
        f"丢弃明细: {dropped_text}",
        f"水印: {watermark_text}",
        f"目录: {manifest.catalog_path or '未识别到目录页'}",
        f"清单文件: {prd_store.manifest_path(manifest.job_id)}",
        "",
        "下一步：为下面每个保留页各派一次 task(subagent_type=\"page_extractor\")，一次只派一页，"
        "description 逐行带上 job_id、page_no、image_path、text_path。同一回合尽量全部并行发出。",
        "",
        *_page_lines(manifest),
        "",
        f"全部页面完成后，派一次 task(subagent_type=\"prd_auditor\")，description 里给出 job_id={manifest.job_id}、"
        f"文档名与保留页数 {manifest.kept_count}。",
        _vision_warning(),
    ]
    return "\n".join(line for line in lines if line is not None)


@tool
async def parse_prd(
    tool_call_id: Annotated[str, InjectedToolCallId],
    runtime: ToolRuntime,
    document_id: Annotated[
        str,
        Field(description="会话已附加文档的 document_id；留空则使用当前会话的附件", max_length=64),
    ] = "",
) -> str:
    """把 PRD 拆成逐页整页高清图与逐页文字，擦除重复水印、丢弃空白模板页，输出页面清单。

    只返回清单摘要和每页的图片/文字路径，不返回页面正文，也不生成图片描述。
    一个清洗任务只调用一次；相同文件会复用已有清单。
    """
    writer = _writer()
    stage = "preparing"
    _report(writer, tool_call_id, stage, detail="正在读取会话附件")

    document = runtime.state.get("active_document") or {}
    target_id = (document_id or document.get("document_id") or "").strip()
    if not target_id:
        _report(writer, tool_call_id, "failed", failed_stage=stage)
        return "当前会话没有附加 PRD 文档，请引导用户先用输入框附近的上传按钮上传。"

    try:
        metadata, content = document_store.read_source(target_id)

        async def progress(stage_name: str, details: dict[str, Any]) -> None:
            _report(writer, tool_call_id, stage_name, **details)

        manifest, reused = await prepare_job(
            store=prd_store,
            filename=metadata.filename,
            content=content,
            document={"document_id": target_id},
            progress=progress,
        )
    except PrdCleanError as exc:
        _report(writer, tool_call_id, "failed", failed_stage=stage, detail=exc.message)
        return f"PRD 拆分失败（{exc.code}）：{exc.message}"
    except TimeoutError:
        _report(writer, tool_call_id, "failed", failed_stage=stage, detail="文档转换超时")
        return "PRD 拆分失败（timeout）：文档转换超时，请重试或拆分文档。"
    except Exception:
        logger.exception("PRD page preparation failed")
        _report(writer, tool_call_id, "failed", failed_stage=stage, detail="内部错误")
        return "PRD 拆分失败（internal_error）：请查看后端日志后重试。"

    _report(
        writer,
        tool_call_id,
        "parsed",
        detail="页面清单已生成",
        page_count=manifest.page_count,
        kept=manifest.kept_count,
        dropped=manifest.dropped_count,
        reused=reused,
    )
    return _manifest_brief(manifest, reused)


@tool
def read_page_text(
    text_path: Annotated[str, Field(description="当前页的文字文件绝对路径", max_length=1024)],
) -> str:
    """读取当前这一页的 OCR 文字，作为看图时的辅助线索。

    只看当前页，不要读其他页；页面文字已擦除重复水印。
    """
    try:
        path = prd_store.resolve_tool_path(text_path)
        if not path.is_file():
            return f"读取失败：文件不存在（{text_path}）。请以整页图为准继续提取。"
        text = path.read_text(encoding="utf-8", errors="replace")
    except PrdCleanError as exc:
        return f"读取失败（{exc.code}）：{exc.message}"
    except OSError:
        return "读取失败：无法读取该页文字文件，请以整页图为准继续提取。"
    if len(text) > MAX_PAGE_TEXT_CHARS:
        text = text[:MAX_PAGE_TEXT_CHARS] + "\n\n（本页文字过长，已截断）"
    return text


@tool
def read_prd_manifest(
    job_id: Annotated[str, Field(description="parse_prd 返回的任务 ID", max_length=64)],
) -> str:
    """读取页面清单摘要：页数、丢弃页及原因、水印、目录路径、每页卡片是否存在。"""
    try:
        manifest = prd_store.read_manifest(job_id)
        if manifest is None:
            return f"读取失败：任务 {job_id} 还没有页面清单，请先运行 parse_prd。"
        index = prd_store.card_index(job_id)
    except PrdCleanError as exc:
        return f"读取失败（{exc.code}）：{exc.message}"
    payload = {
        "job_id": manifest.job_id,
        "document": manifest.document.model_dump(),
        "page_count": manifest.page_count,
        "kept_count": manifest.kept_count,
        "dropped": [
            {"page_no": page.page_no, "reason": page.drop_reason}
            for page in manifest.pages
            if page.dropped
        ],
        "watermarks": [hit.model_dump() for hit in manifest.watermarks],
        "catalog_path": manifest.catalog_path,
        "cards": len(index),
        "pages_without_card": [entry.page_no for entry in index if entry.page_kind == "missing"],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


@tool
def list_page_cards(
    job_id: Annotated[str, Field(description="parse_prd 返回的任务 ID", max_length=64)],
) -> str:
    """列出所有单页卡片的索引：页号、页面类型、标题、章节、控件数、异常数。"""
    try:
        index = prd_store.card_index(job_id)
    except PrdCleanError as exc:
        return f"读取失败（{exc.code}）：{exc.message}"
    if not index:
        return "还没有任何单页卡片。请先让 page_extractor 逐页提取。"
    lines = [
        f"共 {len(index)} 页卡片：",
        "page_no | 类型 | 章节 | 标题 | 控件 | 异常",
    ]
    for entry in index:
        section = " / ".join(entry.section_path)
        lines.append(
            f"{entry.page_no} | {entry.page_kind} | {section} | {entry.title} | "
            f"{entry.control_count} | {entry.anomaly_count}"
        )
    return "\n".join(lines)


@tool
def read_page_cards(
    job_id: Annotated[str, Field(description="parse_prd 返回的任务 ID", max_length=64)],
    page_nos: Annotated[
        list[int],
        Field(description="要读取的页号列表，建议一次不超过 6 页", min_length=1, max_length=12),
    ],
) -> str:
    """按页号读取单页卡片全文（JSON）。分批读取，不要一次要太多。"""
    if not page_nos:
        return "请给出至少一个页号。"
    chunks: list[str] = []
    missing: list[int] = []
    for page_no in page_nos:
        try:
            card = prd_store.read_card(job_id, page_no)
        except PrdCleanError as exc:
            return f"读取失败（{exc.code}）：{exc.message}"
        if card is None:
            missing.append(page_no)
            continue
        chunks.append(json.dumps(card.model_dump(mode="json"), ensure_ascii=False))
    if not chunks:
        return f"这些页还没有卡片：{missing}。"
    body = "\n\n".join(chunks)
    if len(body) > 120_000:
        return "选中的页面卡片过大，请减少页数后重试。"
    if missing:
        body += f"\n\n（缺少卡片的页：{missing}）"
    return body


def _build_clean_prd(payload: dict[str, Any], manifest: PageManifest) -> CleanPRD:
    data = dict(payload)
    data["source"] = CleanPRDSource(
        job_id=manifest.job_id,
        filename=manifest.document.filename,
        page_count=manifest.page_count,
        kept_count=manifest.kept_count,
        audit_model=os.getenv("PRD_AUDIT_MODEL") or os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    ).model_dump()
    data.setdefault("generated_at", utc_now())
    return CleanPRD.model_validate(data)


@tool
def save_clean_prd(
    job_id: Annotated[str, Field(description="parse_prd 返回的任务 ID", max_length=64)],
    payload: Annotated[
        str,
        Field(description="CleanPRD 的 JSON 字符串，按 schema 填写", max_length=MAX_AUDIT_PAYLOAD_CHARS),
    ],
) -> str:
    """校验并保存干净的 PRD 文档（clean_prd.json）。校验失败会返回具体字段错误，修正后重试。"""
    try:
        manifest = prd_store.read_manifest(job_id)
        if manifest is None:
            return "保存失败：任务不存在或还没有页面清单。"
        try:
            raw = json.loads(payload)
        except ValueError as exc:
            return f"保存失败（payload_invalid）：JSON 无法解析，请修正后重试。{exc}"
        if not isinstance(raw, dict):
            return "保存失败（payload_invalid）：顶层必须是 JSON 对象。"
        try:
            clean = _build_clean_prd(raw, manifest)
        except ValueError as exc:
            return f"保存失败（schema_invalid）：{exc}\n请按字段提示修正后重新提交。"
        path = prd_store.save_clean_prd(job_id, clean)
    except PrdCleanError as exc:
        return f"保存失败（{exc.code}）：{exc.message}"

    tag_counts = {tag: 0 for tag in ("NOT_DEVELOPED", "SUSPECT_BUG", "ENTRY_ONLY")}
    for item in clean.items:
        for tag in item.tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    known_pages = {page.page_no for page in manifest.pages if not page.dropped}
    unknown = sorted(
        {
            page_no
            for item in clean.items
            for page_no in item.page_nos
            if page_no not in known_pages
        }
    )
    detail = (
        f"已保存 clean_prd.json：{path}\n"
        f"条目 {len(clean.items)} 条，章节 {len(clean.sections)} 个，术语 {len(clean.glossary)} 条，"
        f"页摘要 {len(clean.pages)} 条；"
        f"NOT_DEVELOPED {tag_counts['NOT_DEVELOPED']} / "
        f"SUSPECT_BUG {tag_counts['SUSPECT_BUG']} / "
        f"ENTRY_ONLY {tag_counts['ENTRY_ONLY']}"
    )
    if unknown:
        detail += f"\n提醒：以下页号不在保留页清单里，请核对：{unknown}"
    return detail


@tool
def save_issues(
    job_id: Annotated[str, Field(description="parse_prd 返回的任务 ID", max_length=64)],
    markdown: Annotated[
        str,
        Field(description="疑点清单正文，Markdown 格式", min_length=1, max_length=MAX_ISSUES_CHARS),
    ],
) -> str:
    """保存供人工快速确认的疑点清单（prd_issues.md）。"""
    try:
        if prd_store.read_manifest(job_id) is None:
            return "保存失败：任务不存在或还没有页面清单。"
        path = prd_store.save_issues(job_id, markdown)
    except PrdCleanError as exc:
        return f"保存失败（{exc.code}）：{exc.message}"
    return f"已保存 prd_issues.md：{path}（{len(markdown)} 字符）"