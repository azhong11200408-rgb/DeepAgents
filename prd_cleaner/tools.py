"""Tools for the PRD cleaning pipeline.

``parse_prd`` is the coordinator's only domain tool: it splits pages and returns
paths, never page content. The extractor gets ``read_page_text``; the auditor
gets read/save tools. All heavy payloads stay on disk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolCallId, tool
from langchain_core.messages import ToolMessage
from langgraph.config import get_stream_writer
from langgraph.types import Command
from pydantic import Field

from case_agent.services.run_logs import (
    bind_run_logging,
    log_run_event,
    run_log_store,
    set_log_stage,
)
from case_agent.services.storage import DocumentStore
from prd_cleaner.errors import PrdCleanError
from prd_cleaner.schemas import (
    MAX_PAGE_TEXT_CHARS,
    CleanPRD,
    CleanPRDSource,
    PageManifest,
)
from prd_cleaner.services.auditor import AuditResult, audit_job
from prd_cleaner.services.extractor import ExtractionSummary, extract_pages
from prd_cleaner.services.pipeline import prepare_job
from prd_cleaner.services.storage import PrdStore, utc_now


logger = logging.getLogger(__name__)
prd_store = PrdStore()
document_store = DocumentStore()
MAX_AUDIT_PAYLOAD_CHARS = 200_000
MAX_ISSUES_CHARS = 60_000
DEFAULT_CLEAN_TIMEOUT_SECONDS = 1800


def _clean_timeout_seconds() -> int:
    raw = os.getenv("PRD_CLEAN_TIMEOUT_SECONDS", str(DEFAULT_CLEAN_TIMEOUT_SECONDS)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_CLEAN_TIMEOUT_SECONDS
    return max(60, min(7200, value))


class _CleanTrace:
    """Builds append-only activity events matching the frontend ExecutionTimeline contract."""

    def __init__(self, writer, tool_call_id: str) -> None:
        self.writer = writer
        self.tool_call_id = tool_call_id
        self._started_at = time.monotonic()
        self._timeline: list[dict[str, Any]] = []
        self._index: dict[str, int] = {}
        self._item_started: dict[str, float] = {}

    def elapsed_ms(self) -> int:
        return max(0, int((time.monotonic() - self._started_at) * 1000))

    def record(
        self,
        item_id: str,
        *,
        kind: str | None = None,
        title: str | None = None,
        status: str = "running",
        detail: str | None = None,
        badge: dict[str, str] | None = None,
    ) -> None:
        idx = self._index.get(item_id)
        existing = self._timeline[idx] if idx is not None else None
        if existing is not None:
            kind = kind or existing["kind"]
            title = title or existing["title"]
            if detail is None:
                detail = existing.get("detail")
            if badge is None:
                badge = existing.get("badge")
        if not kind or not title:
            return
        started = self._item_started.setdefault(item_id, time.monotonic())
        event: dict[str, Any] = {
            "type": "activity_event",
            "tool_call_id": self.tool_call_id,
            "item_id": item_id,
            "kind": kind,
            "title": title,
            "status": status,
            "elapsed_ms": max(0, int((time.monotonic() - started) * 1000)),
        }
        if detail:
            event["detail"] = detail
        if badge:
            event["badge"] = {"text": badge["text"], "tone": badge.get("tone", "neutral")}
        if idx is not None:
            self._timeline[idx] = dict(event)
        else:
            self._index[item_id] = len(self._timeline)
            self._timeline.append(dict(event))
        self.writer(dict(event))

    def timeline(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._timeline]


def _format_clean_summary(
    *,
    manifest: PageManifest,
    extraction: ExtractionSummary | None,
    audit: AuditResult,
    reused_full_cache: bool,
    total_elapsed_ms: int,
) -> str:
    clean = audit.clean_prd
    tags = audit.tag_counts
    elapsed_s = total_elapsed_ms / 1000.0
    lines = [
        f"PRD《{manifest.document.filename}》清洗完成（{'命中全链路缓存' if reused_full_cache else f'总耗时 {elapsed_s:.1f}s'}）。",
        f"- job_id: {manifest.job_id}",
        f"- 清洗成稿: {audit.clean_prd_path}",
        f"- 疑点清单: {audit.issues_path}",
        f"- 页面统计: 共 {manifest.page_count} 页｜保留 {manifest.kept_count} 页｜丢弃 {manifest.dropped_count} 页｜解析引擎 {manifest.converter}",
    ]
    if extraction is not None:
        lines.append(
            f"- 提取通道: 视觉 {extraction.vision_count} 页｜纯文本快通道 {extraction.text_count} 页｜"
            f"缓存复用 {extraction.cached_count} 页｜失败 {len(extraction.failed_pages)} 页"
            f"（提取耗时 {extraction.elapsed_ms / 1000:.1f}s）"
        )
    if audit.missing_pages:
        lines.append(f"- 缺失页号: {audit.missing_pages}")
    lines.append(
        f"- 质检结果: 需求条目 {len(clean.items)} 条｜章节 {len(clean.sections)} 个｜术语 {len(clean.glossary)} 条｜"
        f"模式 {audit.mode}（耗时 {audit.elapsed_ms / 1000:.1f}s）"
    )
    lines.append(
        f"- 高危标签: NOT_DEVELOPED {tags.get('NOT_DEVELOPED', 0)} 条 / "
        f"SUSPECT_BUG {tags.get('SUSPECT_BUG', 0)} 条 / "
        f"ENTRY_ONLY {tags.get('ENTRY_ONLY', 0)} 条"
    )
    flagged = [item for item in clean.items if item.tags]
    if flagged:
        lines.extend(["", "重点高危条目（前 6 条）："])
        for item in flagged[:6]:
            pages_ref = "、".join(f"p{p}" for p in item.page_nos)
            tag_str = "/".join(item.tags)
            lines.append(f"- [{tag_str}] {item.id} {item.title}（{pages_ref}）：{item.tag_reason or item.description[:80]}")
    issues_excerpt = audit.issues_markdown.strip()
    if issues_excerpt:
        if len(issues_excerpt) > 1800:
            issues_excerpt = issues_excerpt[:1800].rstrip() + "\n…（更多疑点请在右侧「清洗与疑点」面板查看完整版）"
        lines.extend(["", "疑点清单摘录：", issues_excerpt])
    return "\n".join(lines)


@tool
async def clean_prd(
    tool_call_id: Annotated[str, InjectedToolCallId],
    runtime: ToolRuntime,
    document_id: Annotated[
        str,
        Field(description="会话已附加文档的 document_id；留空则使用当前会话附件", max_length=64),
    ] = "",
    focus: Annotated[
        str,
        Field(description="可选：用户特别关注的清洗重点或审计方向，不超过 1000 字", max_length=1000),
    ] = "",
    force: Annotated[
        bool,
        Field(description="是否忽略缓存强制重新拆页与提取（默认 false，优先复用缓存加速）"),
    ] = False,
) -> str | Command:
    """一站式高速清洗 PRD：本地优先拆页去水印 → 受控并发逐页提取 → 跨页并行质检与落盘。

    自动输出 clean_prd.json 与 prd_issues.md，并实时推送逐页进度与执行时间线。
    """
    writer = _writer()
    trace = _CleanTrace(writer, tool_call_id)
    stage = "preparing"
    focus_text = focus.strip()

    progress_state: dict[str, Any] = {
        "type": "prd_clean_progress",
        "tool_call_id": tool_call_id,
        "stage": stage,
        "page_count": 0,
        "kept_count": 0,
        "dropped_count": 0,
        "completed": 0,
        "total": 0,
        "vision_count": 0,
        "text_count": 0,
        "cached_count": 0,
        "failed_count": 0,
        "pages": [],
    }
    page_rows: dict[int, dict[str, Any]] = {}

    def emit_progress(**updates: Any) -> None:
        progress_state.update(updates)
        progress_state["elapsed_ms"] = trace.elapsed_ms()
        if page_rows:
            progress_state["pages"] = [page_rows[k] for k in sorted(page_rows)]
        writer(dict(progress_state))

    trace.record("parse", kind="parse", title="拆页与粗清洗", status="running", detail="正在读取会话附件")
    emit_progress(stage="preparing", detail="正在读取会话附件")

    document = runtime.state.get("active_document") or {}
    target_id = (document_id or document.get("document_id") or "").strip()
    if not target_id:
        trace.record("parse", status="error", detail="当前会话没有附加 PRD 文档")
        emit_progress(stage="failed", failed_stage=stage, detail="当前会话没有附加 PRD 文档")
        return "当前会话没有附加 PRD 文档，请引导用户先用输入框附近的上传按钮上传 PDF、DOCX 或 PPTX。"

    doc_title = str(document.get("filename") or target_id or "PRD 清洗")
    log_ctx = bind_run_logging(
        tool_call_id,
        tool="clean_prd",
        title=doc_title,
        stage="preparing",
    )
    log_ctx.__enter__()
    log_run_event(
        "prd_clean_start",
        f"开始清洗 PRD：{doc_title}",
        stage="preparing",
        attributes={"document_id": target_id, "focus": focus_text, "force": force},
    )
    try:
        async with asyncio.timeout(_clean_timeout_seconds()):
            metadata, content = document_store.read_source(target_id)
            run_log_store.update_run_meta(tool_call_id, title=metadata.filename)
            emit_progress(filename=metadata.filename)

            # Stage 1: fast local split (PyMuPDF / Office COM) with automatic Docling fallback.
            async def on_parse_progress(stage_name: str, details: dict[str, Any]) -> None:
                nonlocal stage
                stage = stage_name
                set_log_stage(stage_name)
                detail = str(details.get("detail") or "")
                trace.record("parse", status="running", detail=detail or "正在拆页与粗清洗")
                emit_progress(
                    stage=stage_name,
                    detail=detail,
                    page_count=details.get("page_count", progress_state["page_count"]),
                    kept_count=details.get("kept", progress_state["kept_count"]),
                    dropped_count=details.get("dropped", progress_state["dropped_count"]),
                    converter=details.get("converter", progress_state.get("converter")),
                    cached=bool(details.get("reused")),
                )

            manifest, reused_manifest = await prepare_job(
                store=prd_store,
                filename=metadata.filename,
                content=content,
                document={"document_id": target_id},
                progress=on_parse_progress,
                force=force,
            )

            parse_badge = (
                {"text": "命中缓存", "tone": "neutral"}
                if reused_manifest
                else {"text": f"{manifest.kept_count}/{manifest.page_count} 页", "tone": "added"}
            )
            trace.record(
                "parse",
                status="done",
                title="拆页与粗清洗（复用缓存）" if reused_manifest else f"拆页与粗清洗（{manifest.converter}）",
                detail=(
                    f"共 {manifest.page_count} 页，保留 {manifest.kept_count} 页，"
                    f"丢弃 {manifest.dropped_count} 页，识别水印 {len(manifest.watermarks)} 类"
                ),
                badge=parse_badge,
            )
            emit_progress(
                stage="parsed",
                job_id=manifest.job_id,
                converter=manifest.converter,
                cached=reused_manifest,
                page_count=manifest.page_count,
                kept_count=manifest.kept_count,
                dropped_count=manifest.dropped_count,
                total=manifest.kept_count,
            )

            # Fast full-pipeline cache hit when unchanged document & no custom focus & not forced.
            reused_full = False
            extraction: ExtractionSummary | None = None
            audit_result: AuditResult | None = None
            if not force and not focus_text and reused_manifest:
                try:
                    cached_clean = prd_store.read_clean_prd(manifest.job_id)
                    cached_issues = prd_store.read_issues(manifest.job_id)
                except PrdCleanError:
                    cached_clean, cached_issues = None, None
                if cached_clean is not None and cached_issues is not None:
                    reused_full = True
                    for page in manifest.pages:
                        if page.dropped:
                            continue
                        card = prd_store.read_card(manifest.job_id, page.page_no)
                        page_rows[page.page_no] = {
                            "page_no": page.page_no,
                            "status": "done",
                            "route": "cache",
                            "page_kind": card.page_kind if card else None,
                            "title": card.title if card else f"第 {page.page_no} 页",
                            "anomaly_count": len(card.anomalies) if card else 0,
                        }
                    tag_counts = {tag: 0 for tag in ("NOT_DEVELOPED", "SUSPECT_BUG", "ENTRY_ONLY")}
                    for item in cached_clean.items:
                        for tag in item.tags:
                            tag_counts[tag] = tag_counts.get(tag, 0) + 1
                    audit_result = AuditResult(
                        job_id=manifest.job_id,
                        clean_prd=cached_clean,
                        clean_prd_path=prd_store.clean_prd_path(manifest.job_id),
                        issues_markdown=cached_issues,
                        issues_path=prd_store.issues_path(manifest.job_id),
                        tag_counts=tag_counts,
                        missing_pages=[],
                        mode="cache",
                        elapsed_ms=1,
                    )
                    trace.record(
                        "extract",
                        kind="analyze",
                        title="逐页提取（命中缓存）",
                        status="done",
                        detail=f"直接复用 {manifest.kept_count} 页已提取卡片",
                        badge={"text": "缓存命中", "tone": "neutral"},
                    )
                    trace.record(
                        "audit",
                        kind="generate",
                        title="跨页质检（命中缓存）",
                        status="done",
                        detail=f"直接复用 {len(cached_clean.items)} 条清洗需求与疑点清单",
                        badge={"text": "缓存命中", "tone": "neutral"},
                    )
                    emit_progress(
                        stage="complete",
                        completed=manifest.kept_count,
                        total=manifest.kept_count,
                        cached_count=manifest.kept_count,
                        item_count=len(cached_clean.items),
                        tag_counts=tag_counts,
                        detail="命中全链路清洗缓存，已秒级返回结果",
                    )

            if not reused_full:
                # Stage 2: bounded concurrent single-shot page extraction.
                stage = "extracting"
                trace.record(
                    "extract",
                    kind="analyze",
                    title=f"并发逐页提取（0/{manifest.kept_count}）",
                    status="running",
                    detail="正在按页面复杂度自动分流（纯文本快通道 + 高清整页视觉通道）",
                )

                async def on_extract_progress(ev: dict[str, Any]) -> None:
                    kind = ev.get("event")
                    if kind == "start":
                        for row in ev.get("pages") or []:
                            page_rows[int(row["page_no"])] = dict(row)
                        detail = (
                            f"并发 {ev.get('concurrency')} 路：视觉 {ev.get('vision_planned', 0)} 页 / "
                            f"纯文快通道 {ev.get('text_planned', 0)} 页 / 缓存复用 {ev.get('cached_count', 0)} 页"
                        )
                        trace.record(
                            "extract",
                            title=f"并发逐页提取（{ev.get('completed', 0)}/{ev.get('total', 0)}）",
                            status="running",
                            detail=detail,
                        )
                        emit_progress(
                            stage="extracting",
                            completed=ev.get("completed", 0),
                            total=ev.get("total", manifest.kept_count),
                            cached_count=ev.get("cached_count", 0),
                            detail=detail,
                        )
                    elif kind == "page_start":
                        pno = int(ev["page_no"])
                        row = page_rows.setdefault(pno, {"page_no": pno})
                        row["status"] = "running"
                        row["route"] = ev.get("route", "vision")
                        emit_progress(stage="extracting")
                    elif kind == "page_done":
                        pno = int(ev["page_no"])
                        page_rows[pno] = {
                            "page_no": pno,
                            "status": "done",
                            "route": ev.get("route", "vision"),
                            "page_kind": ev.get("page_kind"),
                            "title": ev.get("title"),
                            "anomaly_count": int(ev.get("anomalies") or 0),
                            "elapsed_ms": int(ev.get("elapsed_ms") or 0),
                        }
                        done = int(ev.get("completed") or 0)
                        total = int(ev.get("total") or manifest.kept_count)
                        detail = (
                            f"已完成 p{pno}「{ev.get('title') or ''}」｜"
                            f"视觉 {ev.get('vision_count', 0)} · 纯文 {ev.get('text_count', 0)} · 缓存 {ev.get('cached_count', 0)}"
                        )
                        trace.record(
                            "extract",
                            title=f"并发逐页提取（{done}/{total}）",
                            status="running",
                            detail=detail,
                        )
                        emit_progress(
                            stage="extracting",
                            completed=done,
                            total=total,
                            vision_count=int(ev.get("vision_count") or 0),
                            text_count=int(ev.get("text_count") or 0),
                            cached_count=int(ev.get("cached_count") or 0),
                            failed_count=int(ev.get("failed_count") or 0),
                            detail=detail,
                        )
                    elif kind == "page_error":
                        pno = int(ev["page_no"])
                        page_rows[pno] = {
                            "page_no": pno,
                            "status": "error",
                            "route": ev.get("route", "vision"),
                            "error": str(ev.get("error") or "提取失败"),
                            "elapsed_ms": int(ev.get("elapsed_ms") or 0),
                        }
                        log_run_event(
                            "prd_page_error",
                            f"第 {pno} 页提取异常：{ev.get('error') or '提取失败'}",
                            level="WARN",
                            stage="extracting",
                            span=f"prd.page.{pno}",
                            attributes={"page_no": pno, "route": ev.get("route")},
                        )
                        done = int(ev.get("completed") or 0)
                        total = int(ev.get("total") or manifest.kept_count)
                        emit_progress(
                            stage="extracting",
                            completed=done,
                            total=total,
                            failed_count=int(ev.get("failed_count") or 0),
                            detail=f"第 {pno} 页提取异常，已跳过并继续其余页面",
                        )

                extraction = await extract_pages(
                    store=prd_store,
                    manifest=manifest,
                    force=force,
                    progress=on_extract_progress,
                )
                extract_badge_tone = "warn" if extraction.failed_pages else "added"
                trace.record(
                    "extract",
                    status="done",
                    title=f"并发逐页提取（{extraction.succeeded}/{extraction.total_pages}）",
                    detail=(
                        f"视觉 {extraction.vision_count} 页 · 纯文 {extraction.text_count} 页 · "
                        f"缓存 {extraction.cached_count} 页 · 失败 {len(extraction.failed_pages)} 页"
                    ),
                    badge={"text": f"{extraction.succeeded} 页卡片", "tone": extract_badge_tone},
                )

                # Stage 3: zero-roundtrip parallel cross-page audit.
                stage = "auditing"
                set_log_stage(stage)
                trace.record(
                    "audit",
                    kind="generate",
                    title="跨页质检与双稿并行生成",
                    status="running",
                    detail="正在统一术语、归并条目、核查三类高危标签，并行产出成稿与疑点清单",
                )
                emit_progress(
                    stage="auditing",
                    detail="正在跨页质检并并行生成 clean_prd.json 与 prd_issues.md",
                )

                async def on_audit_progress(ev: dict[str, Any]) -> None:
                    kind = ev.get("event")
                    if kind == "audit_batches_start":
                        detail = f"文档较大，启动 {ev.get('total_batches')} 个并发质检分片（Map-Reduce）"
                        trace.record("audit", status="running", detail=detail)
                        emit_progress(stage="auditing", detail=detail)
                    elif kind == "audit_batch_done":
                        detail = f"分片质检完成 {ev.get('completed_batches')}/{ev.get('total_batches')}，准备全局收敛"
                        trace.record("audit", status="running", detail=detail)
                        emit_progress(stage="auditing", detail=detail)

                audit_result = await audit_job(
                    store=prd_store,
                    manifest=manifest,
                    failed_pages=extraction.failed_pages,
                    focus=focus_text,
                    progress=on_audit_progress,
                )
                flagged_total = sum(audit_result.tag_counts.values())
                trace.record(
                    "audit",
                    status="done",
                    title="跨页质检与成稿落盘",
                    detail=(
                        f"产出 {len(audit_result.clean_prd.items)} 条需求、{len(audit_result.clean_prd.glossary)} 条规范术语，"
                        f"命中高危标签 {flagged_total} 条"
                    ),
                    badge=(
                        {"text": f"{flagged_total} 项高危", "tone": "warn"}
                        if flagged_total > 0
                        else {"text": f"{len(audit_result.clean_prd.items)} 条需求", "tone": "added"}
                    ),
                )
                emit_progress(
                    stage="complete",
                    item_count=len(audit_result.clean_prd.items),
                    tag_counts=audit_result.tag_counts,
                    detail="清洗成稿与疑点清单已保存",
                )

            assert audit_result is not None
            total_ms = trace.elapsed_ms()
            log_run_event(
                "prd_clean_complete",
                f"PRD 清洗完成：{len(audit_result.clean_prd.items)} 条需求（{total_ms / 1000:.1f}s）",
                stage="complete",
                duration_ms=total_ms,
                attributes={"job_id": manifest.job_id, "reused_full": reused_full},
            )
            run_log_store.finish_run(
                tool_call_id,
                status="completed",
                elapsed_ms=total_ms,
            )
            summary = _format_clean_summary(
                manifest=manifest,
                extraction=extraction,
                audit=audit_result,
                reused_full_cache=reused_full,
                total_elapsed_ms=total_ms,
            )
            artifact = {
                "type": "prd_clean_result",
                "job_id": manifest.job_id,
                "filename": manifest.document.filename,
                "converter": manifest.converter,
                "page_count": manifest.page_count,
                "kept_count": manifest.kept_count,
                "dropped_count": manifest.dropped_count,
                "item_count": len(audit_result.clean_prd.items),
                "section_count": len(audit_result.clean_prd.sections),
                "glossary_count": len(audit_result.clean_prd.glossary),
                "tag_counts": audit_result.tag_counts,
                "vision_count": extraction.vision_count if extraction else 0,
                "text_count": extraction.text_count if extraction else 0,
                "cached_count": extraction.cached_count if extraction else manifest.kept_count,
                "failed_pages": audit_result.missing_pages,
                "reused_full_cache": reused_full,
                "pages": [page_rows[k] for k in sorted(page_rows)],
                "timeline": trace.timeline(),
                "total_elapsed_ms": total_ms,
            }
            return Command(
                update={
                    "prd_job": {
                        "job_id": manifest.job_id,
                        "manifest_path": str(prd_store.manifest_path(manifest.job_id)),
                        "clean_prd_path": str(audit_result.clean_prd_path),
                        "issues_path": str(audit_result.issues_path),
                    },
                    "messages": [
                        ToolMessage(
                            content=summary,
                            tool_call_id=tool_call_id,
                            name="clean_prd",
                            artifact=artifact,
                        )
                    ],
                }
            )
    except PrdCleanError as exc:
        active_item = "parse" if stage in {"preparing", "converting", "cleaning"} else "extract" if stage == "extracting" else "audit"
        log_run_event(
            "prd_clean_failed",
            f"PRD 清洗失败（{exc.code}）：{exc.message}",
            level="ERROR",
            stage=stage,
            duration_ms=trace.elapsed_ms(),
            exc=exc,
            error_code=exc.code,
        )
        run_log_store.finish_run(
            tool_call_id,
            status="error",
            elapsed_ms=trace.elapsed_ms(),
            failed_stage=stage,
            error_code=exc.code,
            error_summary=exc.message,
        )
        trace.record(active_item, status="error", detail=exc.message)
        emit_progress(stage="failed", failed_stage=stage, detail=exc.message)
        return f"PRD 清洗失败（{exc.code}）：{exc.message}"
    except TimeoutError as exc:
        msg = "清洗任务超时，请拆分文档或重试（已提取的单页会自动复用缓存）。"
        log_run_event("prd_clean_timeout", msg, level="ERROR", stage=stage, duration_ms=trace.elapsed_ms(), exc=exc, error_code="timeout")
        run_log_store.finish_run(
            tool_call_id,
            status="error",
            elapsed_ms=trace.elapsed_ms(),
            failed_stage=stage,
            error_code="timeout",
            error_summary=msg,
        )
        trace.record("audit" if stage == "auditing" else "extract", status="error", detail="清洗任务超时")
        emit_progress(stage="failed", failed_stage=stage, detail="清洗任务超时")
        return f"PRD 清洗失败（timeout）：{msg}"
    except Exception as exc:
        logger.exception("PRD cleaning pipeline failed")
        active_item = "parse" if stage in {"preparing", "converting", "cleaning"} else "extract" if stage == "extracting" else "audit"
        log_run_event(
            "prd_clean_internal_error",
            f"PRD 清洗内部异常：{type(exc).__name__}",
            level="ERROR",
            stage=stage,
            duration_ms=trace.elapsed_ms(),
            exc=exc,
            error_code="internal_error",
            include_traceback=True,
        )
        run_log_store.finish_run(
            tool_call_id,
            status="error",
            elapsed_ms=trace.elapsed_ms(),
            failed_stage=stage,
            error_code="internal_error",
            error_summary=str(exc)[:300] or type(exc).__name__,
        )
        trace.record(active_item, status="error", detail="服务内部错误，请查看运行日志")
        emit_progress(stage="failed", failed_stage=stage, detail="服务内部错误")
        return "PRD 清洗失败（internal_error）：请查看运行日志后重试（已提取的单页会自动复用缓存）。"
    finally:
        log_ctx.__exit__(None, None, None)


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
) -> str | Command:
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
    brief = _manifest_brief(manifest, reused)
    # 把清洗任务信息写入图状态，供前端右侧工作台与 PrdContextMiddleware 实时读取
    return Command(
        update={
            "prd_job": {
                "job_id": manifest.job_id,
                "manifest_path": str(prd_store.manifest_path(manifest.job_id)),
                "clean_prd_path": str(prd_store.clean_prd_path(manifest.job_id)),
                "issues_path": str(prd_store.issues_path(manifest.job_id)),
            },
            "messages": [ToolMessage(content=brief, tool_call_id=tool_call_id)],
        }
    )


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