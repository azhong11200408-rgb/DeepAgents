"""DeepAgents tool that orchestrates parsing, generation and persistence."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from typing import Annotated, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.config import get_stream_writer
from pydantic import Field

from case_agent.errors import CaseAgentError
from case_agent.schemas import DocumentMetadata, ParsedDocument
from case_agent.services.generator import (
    CATEGORY_ORDER,
    PRIORITY_ORDER,
    answer_question,
    generate_suite,
    summarize_case_distribution,
)
from case_agent.services.parser import DocumentParser
from case_agent.services.storage import DocumentStore


logger = logging.getLogger(__name__)
store = DocumentStore()
GENERATE_TIMEOUT_SECONDS = 1800
QA_TIMEOUT_SECONDS = 900
_parse_locks: dict[str, asyncio.Lock] = {}

_STAGE_SPECS = (
    ("parse", "解析文档", 1),
    ("analyze", "提取测试点", 0),
    ("generate", "生成测试用例", 0),
    ("save", "保存结果与导出文件", 1),
)
_PROGRESS_STAGE_IDS = {
    "parsing": "parse",
    "analyzing": "analyze",
    "generating": "generate",
    "saving": "save",
}
_CATEGORY_LABELS = {
    "positive": "正向",
    "negative": "反向",
    "boundary": "边界",
    "permission": "权限",
    "exception": "异常",
    "state_transition": "状态转换",
}


class _GenerationTrace:
    """Builds append-only activity events and the live/final task distribution."""

    def __init__(
        self,
        writer: Callable[[dict], object],
        tool_call_id: str,
    ) -> None:
        self.writer = writer
        self.tool_call_id = tool_call_id
        self._started_at = time.monotonic()
        self._stages: dict[str, dict] = {}
        self._stage_order: list[str] = []
        for stage_id, name, total in _STAGE_SPECS:
            self._stages[stage_id] = {
                "id": stage_id,
                "name": name,
                "status": "pending",
                "current": 0,
                "total": total,
                "started_at": None,
                "elapsed_ms": 0,
            }
            self._stage_order.append(stage_id)
        self._timeline: list[dict] = []
        self._activity_index: dict[str, int] = {}
        self._activity_started_at: dict[str, float] = {}
        self._point_count = 0
        self._case_count = 0
        self._question_count = 0
        self._priority_counts = {key: 0 for key in PRIORITY_ORDER}
        self._category_counts = {key: 0 for key in CATEGORY_ORDER}

    @property
    def point_count(self) -> int:
        return self._point_count

    @property
    def case_count(self) -> int:
        return self._case_count

    @property
    def question_count(self) -> int:
        return self._question_count

    def elapsed_ms(self) -> int:
        return max(0, int((time.monotonic() - self._started_at) * 1000))

    @staticmethod
    def _copy_activity(event: dict) -> dict:
        copied = dict(event)
        if "badge" in copied:
            copied["badge"] = dict(copied["badge"])
        return copied

    def record_activity(
        self,
        item_id: str,
        *,
        kind: str | None = None,
        title: str | None = None,
        status: str = "running",
        detail: str | None = None,
        badge: dict | None = None,
    ) -> None:
        existing_index = self._activity_index.get(item_id)
        existing = self._timeline[existing_index] if existing_index is not None else None
        if existing is not None:
            kind = kind or existing["kind"]
            title = title or existing["title"]
            if detail is None:
                detail = existing.get("detail")
            if badge is None:
                badge = existing.get("badge")
        if not kind or not title:
            raise ValueError("New activity items require kind and title")

        started_at = self._activity_started_at.setdefault(item_id, time.monotonic())
        elapsed = max(0, int((time.monotonic() - started_at) * 1000))
        event: dict = {
            "type": "activity_event",
            "tool_call_id": self.tool_call_id,
            "item_id": item_id,
            "kind": kind,
            "title": title,
            "status": status,
            "elapsed_ms": elapsed,
        }
        if detail:
            event["detail"] = detail
        if badge:
            event["badge"] = {
                "text": badge["text"],
                "tone": badge.get("tone", "neutral"),
            }

        recorded = self._copy_activity(event)
        if existing_index is not None:
            self._timeline[existing_index] = recorded
        else:
            self._activity_index[item_id] = len(self._timeline)
            self._timeline.append(recorded)
        self.writer(self._copy_activity(recorded))

    def finish_activity(
        self,
        item_id: str,
        *,
        status: str = "done",
        title: str | None = None,
        detail: str | None = None,
        badge: dict | None = None,
    ) -> None:
        self.record_activity(
            item_id,
            title=title,
            status=status,
            detail=detail,
            badge=badge,
        )

    def fail_activity(
        self,
        item_id: str,
        *,
        detail: str | None = None,
        kind: str = "thinking",
        title: str = "分析文档并规划生成步骤",
    ) -> None:
        if item_id in self._activity_index:
            self.finish_activity(item_id, status="error", detail=detail)
        else:
            self.record_activity(
                item_id,
                kind=kind,
                title=title,
                status="error",
                detail=detail,
            )

    def start_stage(
        self,
        stage_id: str,
        *,
        current: int = 0,
        total: int | None = None,
    ) -> None:
        stage = self._stages[stage_id]
        if stage["started_at"] is None:
            stage["started_at"] = time.monotonic()
        if stage["status"] != "error":
            stage["status"] = "running"
        if total is not None:
            stage["total"] = max(int(total), 0)
        current = max(int(current), 0)
        stage["current"] = min(current, stage["total"]) if stage["total"] else current

    def finish_stage(
        self,
        stage_id: str,
        *,
        current: int | None = None,
        total: int | None = None,
    ) -> None:
        stage = self._stages[stage_id]
        now = time.monotonic()
        if stage["started_at"] is None:
            stage["started_at"] = now
        if total is not None:
            stage["total"] = max(int(total), 0)
        if current is not None:
            stage["current"] = max(int(current), 0)
        elif stage["total"]:
            stage["current"] = stage["total"]
        stage["elapsed_ms"] = max(
            stage["elapsed_ms"],
            int((now - stage["started_at"]) * 1000),
        )
        stage["status"] = "done"

    def fail_stage(self, stage_id: str, *, detail: str | None = None) -> None:
        stage = self._stages[stage_id]
        now = time.monotonic()
        if stage["started_at"] is None:
            stage["started_at"] = now
        stage["elapsed_ms"] = max(
            stage["elapsed_ms"],
            int((now - stage["started_at"]) * 1000),
        )
        stage["status"] = "error"
        running = [
            item
            for item in reversed(self._timeline)
            if item["kind"] == stage_id and item["status"] == "running"
        ]
        if running:
            self.finish_activity(running[0]["item_id"], status="error", detail=detail)
        else:
            self.record_activity(
                f"{stage_id}-error",
                kind=stage_id,
                title=f"{stage['name']}失败",
                status="error",
                detail=detail,
            )

    def set_counts(
        self,
        *,
        point_count: int | None = None,
        case_count: int | None = None,
        question_count: int | None = None,
        priority_counts: dict | None = None,
        category_counts: dict | None = None,
    ) -> None:
        if point_count is not None:
            self._point_count = max(0, int(point_count))
        if case_count is not None:
            self._case_count = max(0, int(case_count))
        if question_count is not None:
            self._question_count = max(0, int(question_count))
        if priority_counts is not None:
            for key in PRIORITY_ORDER:
                self._priority_counts[key] = max(0, int(priority_counts.get(key, 0)))
        if category_counts is not None:
            for key in CATEGORY_ORDER:
                self._category_counts[key] = max(0, int(category_counts.get(key, 0)))

    def _stage_snapshot(self, stage: dict) -> dict:
        elapsed = stage["elapsed_ms"]
        if stage["status"] == "running" and stage["started_at"] is not None:
            elapsed = max(
                elapsed,
                int((time.monotonic() - stage["started_at"]) * 1000),
            )
        return {
            "id": stage["id"],
            "name": stage["name"],
            "status": stage["status"],
            "current": stage["current"],
            "total": stage["total"],
            "elapsed_ms": elapsed,
        }

    def distribution(self) -> dict:
        return {
            "type": "task_distribution",
            "tool_call_id": self.tool_call_id,
            "stages": [
                self._stage_snapshot(self._stages[stage_id])
                for stage_id in self._stage_order
            ],
            "priority_counts": dict(self._priority_counts),
            "category_counts": dict(self._category_counts),
            "point_count": self._point_count,
            "case_count": self._case_count,
            "question_count": self._question_count,
        }

    def emit_distribution(self) -> None:
        self.writer(self.distribution())

    def timeline(self) -> list[dict]:
        return [self._copy_activity(item) for item in self._timeline]

    def _complete_or_synthesize_stage(
        self,
        stage_id: str,
        *,
        item_id: str,
        title: str,
        detail: str,
        badge: dict,
    ) -> None:
        has_items = any(item["kind"] == stage_id for item in self._timeline)
        stage = self._stages[stage_id]
        if has_items:
            if stage["status"] != "done":
                total = stage["total"] or 1
                self.finish_stage(stage_id, current=total, total=total)
            return
        total = stage["total"] or 1
        self.finish_stage(stage_id, current=total, total=total)
        self.record_activity(
            item_id,
            kind=stage_id,
            title=title,
            status="done",
            detail=detail,
            badge=badge,
        )

    def apply_suite(self, suite) -> None:
        priority_counts, category_counts = summarize_case_distribution(suite.cases)
        self.set_counts(
            point_count=len(suite.points),
            case_count=len(suite.cases),
            question_count=len(suite.open_questions),
            priority_counts=priority_counts,
            category_counts=category_counts,
        )
        self._complete_or_synthesize_stage(
            "analyze",
            item_id="analyze-summary",
            title="提取测试点",
            detail=f"共提取 {len(suite.points)} 个测试点、{len(suite.open_questions)} 个待澄清问题",
            badge={"text": f"+{len(suite.points)} 测试点", "tone": "added"},
        )
        self._complete_or_synthesize_stage(
            "generate",
            item_id="generate-summary",
            title="生成测试用例",
            detail=f"共生成 {len(suite.cases)} 条测试用例",
            badge={"text": f"+{len(suite.cases)} 用例", "tone": "added"},
        )


def _summary(suite) -> str:
    priority_counts, category_counts = summarize_case_distribution(suite.cases)
    priority_text = " / ".join(
        f"{priority} {priority_counts[priority]}" for priority in PRIORITY_ORDER
    )
    category_text = " / ".join(
        f"{_CATEGORY_LABELS[category]} {category_counts[category]}"
        for category in CATEGORY_ORDER
    )
    lines = [
        f"文档《{suite.title}》已生成 {len(suite.points)} 个测试点、"
        f"{len(suite.cases)} 条测试用例，待澄清问题 {len(suite.open_questions)} 个。",
        f"优先级分布：{priority_text}",
        f"测试类型分布：{category_text}",
    ]
    if suite.open_questions:
        lines.extend(["", "重点待澄清问题："])
        lines.extend(f"- {question}" for question in suite.open_questions[:5])
        if len(suite.open_questions) > 5:
            lines.append(f"- 其余 {len(suite.open_questions) - 5} 个问题请查看工作台。")
    else:
        lines.extend(["", "重点待澄清问题：无"])
    lines.extend(["", "完整结果已保存，可在工作台预览并导出 Excel、JSON 或 Markdown。"])
    return "\n".join(lines)


async def _load_parsed_document(
    document_id: str,
    report: Callable[[dict], None] | None = None,
) -> tuple[DocumentMetadata, ParsedDocument]:
    metadata, content = store.read_source(document_id)
    parser = DocumentParser()
    cache_key = parser.cache_key(metadata.filename, content)

    def emit(stage: str, **details) -> None:
        if report is not None:
            report({"stage": stage, **details})

    def use_cache(markdown: str, source: str) -> tuple[DocumentMetadata, ParsedDocument]:
        if source == "shared":
            store.save_parsed_markdown(document_id, markdown, cache_key)
        else:
            store.save_shared_parsed_markdown(cache_key, markdown)
        emit(
            "parsing",
            cached=True,
            cache_source=source,
            detail="已复用相同文件与解析配置的缓存",
        )
        return metadata, ParsedDocument(filename=metadata.filename, markdown=markdown)

    cached = store.get_parsed_markdown(document_id, cache_key)
    if cached:
        return use_cache(cached, "document")
    shared = store.get_shared_parsed_markdown(cache_key)
    if shared:
        return use_cache(shared, "shared")

    lock = _parse_locks.setdefault(cache_key, asyncio.Lock())
    emit(
        "parsing",
        cached=False,
        waiting=lock.locked(),
        detail=(
            "相同文档正在解析，完成后将直接复用结果"
            if lock.locked()
            else "正在准备文档解析"
        ),
    )
    async with lock:
        cached = store.get_parsed_markdown(document_id, cache_key)
        if cached:
            return use_cache(cached, "document")
        shared = store.get_shared_parsed_markdown(cache_key)
        if shared:
            return use_cache(shared, "shared")
        parsed = await parser.convert(
            metadata.filename,
            content,
            progress=lambda event: emit(**event),
        )
        store.save_shared_parsed_markdown(cache_key, parsed.markdown)
        store.save_parsed_markdown(document_id, parsed.markdown, cache_key)
    return metadata, parsed


@tool(response_format="content_and_artifact")
async def generate_test_cases(
    tool_call_id: Annotated[str, InjectedToolCallId],
    runtime: ToolRuntime,
    focus: Annotated[
        str,
        Field(description="用户额外关注的业务模块或用例类型，不超过 2000 字；无则留空", max_length=2000),
    ] = "",
    locale: Annotated[Literal["zh", "en"], Field(description="用例输出语言")] = "zh",
) -> tuple[str, dict | None]:
    """根据当前会话已上传的需求文档生成测试点、手工测试用例和待澄清问题。

    文档解析、长文档分段、原文依据、覆盖率校验和结果保存均由工具自动完成。
    用户要求生成、补充或重新生成测试用例时调用一次本工具。
    """
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        writer = lambda _: None

    trace = _GenerationTrace(writer, tool_call_id)
    stage = "preparing"

    def report(stage_name: str, **details) -> None:
        writer(
            {
                "type": "test_case_progress",
                "tool_call_id": tool_call_id,
                "stage": stage_name,
                **details,
            }
        )

    def fail_trace(detail: str) -> None:
        stage_id = _PROGRESS_STAGE_IDS.get(stage)
        if stage_id:
            trace.fail_stage(stage_id, detail=detail)
        else:
            trace.fail_activity("plan", detail=detail)
        trace.emit_distribution()

    async def generation_progress(event: dict) -> None:
        nonlocal stage
        event_stage = event["stage"]
        stage = event_stage
        status = event.get("status", "running")
        current = int(event.get("current") or 0)
        total = int(event.get("total") or 0)
        report(event_stage, current=event.get("current"), total=event.get("total"))

        if event_stage == "analyzing":
            trace.set_counts(
                point_count=event.get("point_count", trace.point_count),
                question_count=event.get("question_count", trace.question_count),
            )
            item_id = f"analyze-{current}"
            title = f"提取测试点（分段 {current}/{total}）"
            if status == "done":
                added = int(event.get("points_added") or 0)
                questions_added = int(event.get("questions_added") or 0)
                if added > 0:
                    badge = {"text": f"+{added} 测试点", "tone": "added"}
                elif questions_added > 0:
                    badge = {"text": f"+{questions_added} 待澄清", "tone": "warn"}
                else:
                    badge = None
                trace.finish_activity(
                    item_id,
                    detail=(
                        f"累计 {trace.point_count} 个测试点、"
                        f"{trace.question_count} 个待澄清问题"
                    ),
                    badge=badge,
                )
                if total > 0 and current >= total:
                    trace.finish_stage("analyze", current=current, total=total)
                else:
                    trace.start_stage("analyze", current=current, total=total)
            else:
                trace.record_activity(
                    item_id,
                    kind="analyze",
                    title=title,
                    status="running",
                    detail=f"正在阅读第 {current}/{total} 段需求",
                )
                trace.start_stage("analyze", current=max(current - 1, 0), total=total)

        elif event_stage == "generating":
            trace.set_counts(
                case_count=event.get("case_count", trace.case_count),
                priority_counts=event.get("priority_counts"),
                category_counts=event.get("category_counts"),
            )
            item_id = f"generate-{current}"
            title = f"生成测试用例（批次 {current}/{total}）"
            if status == "done":
                added = int(event.get("cases_added") or 0)
                badge = (
                    {"text": f"+{added} 用例", "tone": "added"} if added > 0 else None
                )
                trace.finish_activity(
                    item_id,
                    detail=f"累计生成 {trace.case_count} 条测试用例",
                    badge=badge,
                )
                if total > 0 and current >= total:
                    trace.finish_stage("generate", current=current, total=total)
                else:
                    trace.start_stage("generate", current=current, total=total)
            else:
                trace.record_activity(
                    item_id,
                    kind="generate",
                    title=title,
                    status="running",
                    detail=f"正在为第 {current}/{total} 批测试点编写用例",
                )
                trace.start_stage("generate", current=max(current - 1, 0), total=total)

        trace.emit_distribution()

    trace.record_activity(
        "plan",
        kind="thinking",
        title="分析文档并规划生成步骤",
        status="running",
    )
    trace.emit_distribution()

    document = runtime.state.get("active_document")
    if not document:
        trace.fail_activity("plan", detail="当前会话没有附加文档")
        trace.emit_distribution()
        report("failed", failed_stage=stage)
        return "当前会话没有附加文档，请引导用户先上传需求文档。", None

    focus_text = focus.strip()
    language_label = "简体中文" if locale == "zh" else "English"
    plan_detail = (
        f"目标文档：{document.get('filename') or '当前文档'} · 输出语言：{language_label}"
    )
    if focus_text:
        plan_detail += f" · 侧重：{focus_text}"
    trace.finish_activity("plan", detail=plan_detail)
    trace.emit_distribution()

    document_id = document.get("document_id", "")
    try:
        async with asyncio.timeout(GENERATE_TIMEOUT_SECONDS):
            stage = "parsing"
            parse_cached = False
            trace.record_activity(
                "parse",
                kind="parse",
                title="解析需求文档",
                status="running",
                detail="正在准备解析文档",
            )
            trace.start_stage("parse", current=0, total=1)
            trace.emit_distribution()

            def parsing_progress(event: dict) -> None:
                nonlocal stage, parse_cached
                stage = "parsing"
                parse_cached = parse_cached or bool(event.get("cached"))
                report(
                    stage,
                    cached=event.get("cached"),
                    cache_source=event.get("cache_source"),
                    waiting=event.get("waiting"),
                    detail=event.get("detail"),
                    elapsed_seconds=event.get("elapsed_seconds"),
                )
                trace.record_activity(
                    "parse",
                    status="running",
                    detail=event.get("detail") or "正在解析文档",
                )
                trace.emit_distribution()

            metadata, parsed = await _load_parsed_document(
                document_id,
                parsing_progress,
            )
            trace.finish_activity(
                "parse",
                title="读取已解析文档" if parse_cached else "解析需求文档",
                detail=(
                    "已复用解析缓存"
                    if parse_cached
                    else f"文档解析完成，共 {len(parsed.markdown)} 字符"
                ),
                badge={"text": "缓存命中", "tone": "neutral"} if parse_cached else None,
            )
            trace.finish_stage("parse", current=1, total=1)
            trace.emit_distribution()

            stage = "analyzing"
            report(stage)
            suite = await generate_suite(
                parsed,
                metadata,
                suite_id=store.new_suite_id(),
                model_id=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                locale=locale,
                focus=focus_text,
                progress=generation_progress,
            )
            trace.apply_suite(suite)
            trace.emit_distribution()

            stage = "saving"
            report(stage)
            trace.record_activity(
                "save",
                kind="save",
                title="保存测试用例与导出文件",
                status="running",
                detail="正在保存结果并准备导出文件",
            )
            trace.start_stage("save", current=0, total=1)
            trace.emit_distribution()
            store.save_suite(suite)
            trace.finish_activity(
                "save",
                detail=(
                    f"已保存 {len(suite.points)} 个测试点、{len(suite.cases)} 条测试用例，"
                    "可预览并导出 Excel、JSON 或 Markdown"
                ),
            )
            trace.finish_stage("save", current=1, total=1)
            trace.emit_distribution()
        stage = "complete"
        report(stage)
        artifact = {
            "type": "test_case_suite",
            "suite_id": suite.suite_id,
            "title": suite.title,
            "point_count": len(suite.points),
            "case_count": len(suite.cases),
            "question_count": len(suite.open_questions),
            "timeline": trace.timeline(),
            "total_elapsed_ms": trace.elapsed_ms(),
            "distribution": trace.distribution(),
        }
        return _summary(suite), artifact
    except CaseAgentError as exc:
        fail_trace(exc.message)
        report("failed", failed_stage=stage)
        return f"生成失败（{exc.code}）：{exc.message}", None
    except TimeoutError:
        fail_trace("文档处理超时，请按业务模块拆分后重试。")
        report("failed", failed_stage=stage)
        return "生成失败（job_timeout）：文档处理超时，请按业务模块拆分后重试。", None
    except Exception:
        logger.exception("Test case generation failed")
        fail_trace("服务内部处理失败，请查看后端日志后重试。")
        report("failed", failed_stage=stage)
        return "生成失败（internal_error）：服务内部处理失败，请查看后端日志后重试。", None


@tool
async def answer_document_question(
    tool_call_id: Annotated[str, InjectedToolCallId],
    runtime: ToolRuntime,
    question: Annotated[
        str,
        Field(description="用户针对当前文档提出的问题", min_length=1, max_length=2000),
    ],
) -> str:
    """根据当前会话已上传的文档回答内容、摘要、图片、地点、日期等问题。

    文档解析和缓存由工具自动完成。普通文档问答调用一次，不生成测试用例。
    """
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        writer = lambda _: None

    stage = "preparing"
    used_cache = False

    def report(stage_name: str, **details) -> None:
        writer(
            {
                "type": "document_qa_progress",
                "tool_call_id": tool_call_id,
                "stage": stage_name,
                **details,
            }
        )

    def parsing_progress(event: dict) -> None:
        nonlocal stage, used_cache
        stage = event.get("stage", "parsing")
        used_cache = used_cache or bool(event.get("cached"))
        report(
            stage,
            cached=event.get("cached"),
            cache_source=event.get("cache_source"),
            waiting=event.get("waiting"),
            detail=event.get("detail"),
            elapsed_seconds=event.get("elapsed_seconds"),
        )

    report(stage)
    document = runtime.state.get("active_document")
    if not document:
        report("failed", failed_stage=stage)
        return "当前会话没有附加文档，请先使用输入框附近的上传按钮。"

    document_id = document.get("document_id", "")
    try:
        async with asyncio.timeout(QA_TIMEOUT_SECONDS):
            _, parsed = await _load_parsed_document(document_id, parsing_progress)
            stage = "answering"
            report(stage, cached=used_cache, detail="文档内容已就绪，正在组织答案")
            answer = await answer_question(
                parsed,
                question,
                model_id=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            )
        stage = "complete"
        report(
            stage,
            cached=used_cache,
            detail="已复用解析缓存并完成回答" if used_cache else "文档解析与回答已完成",
        )
        return answer
    except CaseAgentError as exc:
        report("failed", failed_stage=stage, detail=exc.message)
        return f"文档问答失败（{exc.code}）：{exc.message}"
    except TimeoutError:
        report("failed", failed_stage=stage, detail="文档处理超时")
        return "文档问答失败（job_timeout）：文档处理超时，请缩小问题范围或拆分文档后重试。"
    except Exception:
        logger.exception("Document question answering failed")
        report("failed", failed_stage=stage, detail="服务内部处理失败")
        return "文档问答失败（internal_error）：服务内部处理失败，请查看后端日志后重试。"
