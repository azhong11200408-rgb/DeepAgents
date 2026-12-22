"""DeepAgents tool that orchestrates parsing, generation and persistence."""

from __future__ import annotations

import asyncio
import json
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
from case_agent.services.checkpoints import checkpoint_store
from case_agent.services.generator import (
    CATEGORY_ORDER,
    PRIORITY_ORDER,
    answer_question,
    generate_suite,
    supplement_suite,
    summarize_case_distribution,
)
from case_agent.services.parser import DocumentParser
from case_agent.services.run_logs import (
    bind_run_logging,
    log_run_event,
    run_log_store,
    set_log_stage,
)
from case_agent.services.skills_loader import (
    list_available_skills,
    load_skill_guidance,
)
from case_agent.services.storage import DocumentStore
from case_agent.services.suite_auditor import audit_test_suite


logger = logging.getLogger(__name__)
store = DocumentStore()


def _env_seconds(name: str, default: int) -> int:
    """Read a timeout in seconds from the environment; invalid values fall back to the default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(60, min(7200, value))


# 大文档会先解析（可能数分钟）再分块并发生成，整体耗时会明显拉长，
# 因此默认放宽到 60 分钟，并允许用环境变量按需调整。
GENERATE_TIMEOUT_SECONDS = _env_seconds("CASE_GENERATE_TIMEOUT_SECONDS", 3600)
QA_TIMEOUT_SECONDS = _env_seconds("CASE_QA_TIMEOUT_SECONDS", 1800)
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
        kind: str | None = None,
        status: str = "done",
        title: str | None = None,
        detail: str | None = None,
        badge: dict | None = None,
    ) -> None:
        self.record_activity(
            item_id,
            kind=kind,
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
        capped = min(current, stage["total"]) if stage["total"] else current
        # 并发回调乱序到达时只允许单调递增，避免进度回退
        stage["current"] = max(stage["current"], capped)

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


def _skill_labels(skill_names: list[str]) -> str:
    display_names = {
        skill["name"]: skill.get("display_name") or skill["name"]
        for skill in list_available_skills()
    }
    return "、".join(display_names.get(name, name) for name in skill_names)


def audit_summary(audit: dict) -> dict:
    """Lightweight quality summary attached to the suite artifact for the frontend badge."""
    return {
        "quality_score": int(audit["quality_score"]),
        "vague_expectation_case_count": int(audit["vague_expectation_case_count"]),
        "duplicate_pair_count": int(audit["duplicate_pair_count"]),
        "positive_only_count": len(audit["positive_only_point_ids"]),
        "priority_status": audit["priority_health"]["status"],
    }


def _suite_artifact(suite, trace: "_GenerationTrace", audit: dict | None = None) -> dict:
    artifact = {
        "type": "test_case_suite",
        "suite_id": suite.suite_id,
        "title": suite.title,
        "point_count": len(suite.points),
        "case_count": len(suite.cases),
        "question_count": len(suite.open_questions),
        "applied_skills": list(suite.applied_skills),
        "timeline": trace.timeline(),
        "total_elapsed_ms": trace.elapsed_ms(),
        "distribution": trace.distribution(),
    }
    if audit is not None:
        artifact["audit_summary"] = audit_summary(audit)
    return artifact


def _summary(suite, audit: dict | None = None) -> str:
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
        f"{len(suite.cases)} 条测试用例，待澄清问题 {len(suite.open_questions)} 个。"
    ]
    if audit is not None:
        lines.append(
            f"质量分 {audit['quality_score']}/100：模糊预期 {audit['vague_expectation_case_count']} 条、"
            f"疑似重复 {audit['duplicate_pair_count']} 对、单点覆盖缺口 {len(audit['positive_only_point_ids'])} 个、"
            f"优先级健康度 {audit['priority_health']['status']}。"
        )
    lines.extend([f"优先级分布：{priority_text}", f"测试类型分布：{category_text}"])
    if suite.applied_skills:
        lines.append(f"生效技能：{_skill_labels(suite.applied_skills)}")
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


# --------------------------------------------------------------------------- #
# 共享：把 generator 的进度事件翻译成时间线节点（generate / supplement 复用）
# --------------------------------------------------------------------------- #
async def _relay_generation_progress(
    trace: "_GenerationTrace",
    report: Callable[[str], None],
    event: dict,
) -> None:
    event_stage = event["stage"]
    status = event.get("status", "running")
    current = int(event.get("current") or 0)
    total = int(event.get("total") or 0)
    report(event_stage, current=event.get("current"), total=event.get("total"))

    if event_stage == "analyzing":
        trace.set_counts(
            point_count=event.get("point_count", trace.point_count),
            question_count=event.get("question_count", trace.question_count),
        )
        if status == "done":
            # 并发模式下最后完成的分段下标由 segment 给出；单分段时即 current
            segment = int(event.get("segment") or current or total or 1)
            added = int(event.get("points_added") or 0)
            questions_added = int(event.get("questions_added") or 0)
            if total > 1:
                added = int(event.get("segment_points_added") or 0)
                questions_added = int(event.get("segment_questions_added") or 0)
            if added > 0:
                badge = {"text": f"+{added} 测试点", "tone": "added"}
            elif questions_added > 0:
                badge = {"text": f"+{questions_added} 待澄清", "tone": "warn"}
            else:
                badge = None
            trace.finish_activity(
                f"analyze-{segment}",
                kind="analyze",
                title=f"提取测试点（分段 {segment}/{total}）",
                detail=(
                    f"累计 {trace.point_count} 个测试点、"
                    f"{trace.question_count} 个待澄清问题"
                ),
                badge=badge,
            )
            trace.finish_stage("analyze", current=current or total, total=total)
        elif "segment" in event:
            # 某个分段刚完成（current 为共享已完成计数器，单调递增）
            segment = int(event.get("segment") or 0)
            added = int(event.get("points_added") or 0)
            questions_added = int(event.get("questions_added") or 0)
            if added > 0:
                badge = {"text": f"+{added} 测试点", "tone": "added"}
            elif questions_added > 0:
                badge = {"text": f"+{questions_added} 待澄清", "tone": "warn"}
            else:
                badge = None
            trace.finish_activity(
                f"analyze-{segment}",
                kind="analyze",
                title=f"提取测试点（分段 {segment}/{total}）",
                detail=(
                    f"累计 {trace.point_count} 个测试点、"
                    f"{trace.question_count} 个待澄清问题"
                ),
                badge=badge,
            )
            trace.start_stage("analyze", current=current, total=total)
        else:
            trace.record_activity(
                f"analyze-{current + 1}",
                kind="analyze",
                title=f"提取测试点（分段 {current + 1}/{total}）",
                status="running",
                detail=f"正在阅读第 {current + 1}/{total} 段需求",
            )
            trace.start_stage("analyze", current=current, total=total)

    elif event_stage == "generating":
        trace.set_counts(
            case_count=event.get("case_count", trace.case_count),
            priority_counts=event.get("priority_counts"),
            category_counts=event.get("category_counts"),
        )
        if status == "done":
            batch = int(event.get("batch") or current or total or 1)
            added = int(event.get("cases_added") or 0)
            if total > 1:
                added = int(event.get("segment_cases_added") or 0)
            badge = (
                {"text": f"+{added} 用例", "tone": "added"} if added > 0 else None
            )
            trace.finish_activity(
                f"generate-{batch}",
                kind="generate",
                title=f"生成测试用例（批次 {batch}/{total}）",
                detail=f"累计生成 {trace.case_count} 条测试用例",
                badge=badge,
            )
            trace.finish_stage("generate", current=current or total, total=total)
        elif "batch" in event:
            batch = int(event.get("batch") or 0)
            added = int(event.get("cases_added") or 0)
            badge = (
                {"text": f"+{added} 用例", "tone": "added"} if added > 0 else None
            )
            trace.finish_activity(
                f"generate-{batch}",
                kind="generate",
                title=f"生成测试用例（批次 {batch}/{total}）",
                detail=f"累计生成 {trace.case_count} 条测试用例",
                badge=badge,
            )
            trace.start_stage("generate", current=current, total=total)
        else:
            trace.record_activity(
                f"generate-{current + 1}",
                kind="generate",
                title=f"生成测试用例（批次 {current + 1}/{total}）",
                status="running",
                detail=f"正在为第 {current + 1}/{total} 批测试点编写用例",
            )
            trace.start_stage("generate", current=current, total=total)

    trace.emit_distribution()


@tool(response_format="content_and_artifact")
async def generate_test_cases(
    tool_call_id: Annotated[str, InjectedToolCallId],
    runtime: ToolRuntime,
    focus: Annotated[
        str,
        Field(description="用户额外关注的业务模块或用例类型，不超过 2000 字；无则留空", max_length=2000),
    ] = "",
    locale: Annotated[Literal["zh", "en"], Field(description="用例输出语言")] = "zh",
    skill_names: Annotated[
        list[str],
        Field(
            description=(
                "本次已阅读或匹配激活的 QA 生成类技能名称列表（最多 3 个，如 "
                "['qa-test-design-core', 'qa-mobile-app']）；不传则仅用通用规则"
            ),
            max_length=8,
        ),
    ] = [],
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
        if event["stage"] in {"analyzing", "generating"}:
            stage = event["stage"]
        await _relay_generation_progress(trace, report, event)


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

    guidance = load_skill_guidance(skill_names)
    if guidance.applied_skills:
        labels = "、".join(
            guidance.display_names.get(name, name) for name in guidance.applied_skills
        )
        trace.record_activity(
            "skills",
            kind="thinking",
            title=f"已加载 QA 技能（{len(guidance.applied_skills)} 个）",
            status="done",
            detail=labels,
            badge={"text": "技能增强", "tone": "added"},
        )
        trace.emit_distribution()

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
    doc_title = str(document.get("filename") or document_id or "测试用例生成")
    with bind_run_logging(
        tool_call_id,
        tool="generate_test_cases",
        title=doc_title,
        stage="preparing",
    ):
        log_run_event(
            "run_start",
            f"开始生成测试用例：{doc_title}",
            stage="preparing",
            attributes={
                "document_id": document_id,
                "locale": locale,
                "focus": focus_text,
                "skills": guidance.applied_skills,
            },
        )
        try:
            async with asyncio.timeout(GENERATE_TIMEOUT_SECONDS):
                stage = "parsing"
                set_log_stage(stage)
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
                log_run_event(
                    "parse_done",
                    f"文档解析完成（{'命中缓存' if parse_cached else '新解析'}，共 {len(parsed.markdown)} 字符）",
                    stage="parsing",
                    attributes={"cached": parse_cached, "chars": len(parsed.markdown)},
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
                set_log_stage(stage)
                report(stage)
                suite = await generate_suite(
                    parsed,
                    metadata,
                    suite_id=store.new_suite_id(),
                    model_id=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                    locale=locale,
                    focus=focus_text,
                    progress=generation_progress,
                    skill_guidance=guidance,
                    checkpoint_store=checkpoint_store,
                )
                trace.apply_suite(suite)
                trace.emit_distribution()

                stage = "saving"
                set_log_stage(stage)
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
                # 生成完 0 成本顺手做一次确定性质量体检，把轻量摘要挂到 artifact
                audit = audit_test_suite(suite)
                trace.finish_activity(
                    "save",
                    detail=(
                        f"已保存 {len(suite.points)} 个测试点、{len(suite.cases)} 条测试用例，"
                        f"质量分 {audit['quality_score']}，可预览并导出 Excel、JSON 或 Markdown"
                    ),
                    badge={"text": f"质量分 {audit['quality_score']}", "tone": "added"},
                )
                trace.finish_stage("save", current=1, total=1)
                trace.emit_distribution()
            stage = "complete"
            set_log_stage(stage)
            log_run_event(
                "run_complete",
                f"测试用例生成完成：{len(suite.points)} 测试点 / {len(suite.cases)} 用例 / 质量分 {audit['quality_score']}",
                stage="complete",
                duration_ms=trace.elapsed_ms(),
                attributes={
                    "suite_id": suite.suite_id,
                    "point_count": len(suite.points),
                    "case_count": len(suite.cases),
                    "quality_score": audit["quality_score"],
                },
            )
            run_log_store.finish_run(
                tool_call_id,
                status="completed",
                elapsed_ms=trace.elapsed_ms(),
            )
            report(stage)
            artifact = _suite_artifact(suite, trace, audit)
            return _summary(suite, audit), artifact
        except CaseAgentError as exc:
            log_run_event(
                "run_failed",
                f"生成失败（{exc.code}）：{exc.message}",
                level="ERROR",
                stage=stage,
                duration_ms=trace.elapsed_ms(),
                attributes=exc.details or None,
                exc=exc,
                error_code=exc.code,
                include_traceback=False,
            )
            run_log_store.finish_run(
                tool_call_id,
                status="error",
                elapsed_ms=trace.elapsed_ms(),
                failed_stage=stage,
                error_code=exc.code,
                error_summary=exc.message,
                checkpoint_progress=str(exc.details.get("checkpoint_progress") or "") or None,
            )
            fail_trace(exc.message)
            report("failed", failed_stage=stage)
            return f"生成失败（{exc.code}）：{exc.message}", None
        except TimeoutError as exc:
            msg = "文档处理超时：文档较大或模型响应较慢，可缩小范围后重试。"
            log_run_event(
                "run_timeout",
                msg,
                level="ERROR",
                stage=stage,
                duration_ms=trace.elapsed_ms(),
                exc=exc,
                error_code="job_timeout",
            )
            run_log_store.finish_run(
                tool_call_id,
                status="error",
                elapsed_ms=trace.elapsed_ms(),
                failed_stage=stage,
                error_code="job_timeout",
                error_summary=msg,
            )
            fail_trace(msg)
            report("failed", failed_stage=stage)
            return f"生成失败（job_timeout）：{msg}", None
        except Exception as exc:
            logger.exception("Test case generation failed")
            msg = "服务内部处理失败，请查看运行日志后重试。"
            log_run_event(
                "run_internal_error",
                f"{msg}（{type(exc).__name__}）",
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
            fail_trace(msg)
            report("failed", failed_stage=stage)
            return f"生成失败（internal_error）：{msg}", None


@tool(response_format="content_and_artifact")
async def supplement_test_cases(
    tool_call_id: Annotated[str, InjectedToolCallId],
    runtime: ToolRuntime,
    target_point_ids: Annotated[
        list[str],
        Field(description="要补充用例的既有测试点 ID 列表（如 ['TP-003']）；留空则按 focus 补充新测试点", max_length=20),
    ] = [],
    focus: Annotated[
        str,
        Field(description="补充关注点：要补漏的边界/异常场景、已确认的疑点或业务模块；target_point_ids 为空时必填", max_length=2000),
    ] = "",
    suite_id: Annotated[str, Field(description="要补充的套件 ID；留空自动取当前会话最新套件", max_length=64)] = "",
    locale: Annotated[Literal["zh", "en"], Field(description="用例输出语言")] = "zh",
    skill_names: Annotated[
        list[str],
        Field(description="本次启用的 QA 生成类技能名称列表（最多 3 个）", max_length=8),
    ] = [],
) -> tuple[str, dict | None]:
    """在既有测试套件上增量补充测试用例并合并保存为新版本，原套件文件保持不变。

    当用户针对既有套件要求「补充某测试点用例 / 按已确认疑点补漏 / 补某类边界异常场景」时调用本工具，
    而不是全量重跑 generate_test_cases。指定 target_point_ids 时只为这些测试点追加用例；
    否则围绕 focus 从文档中补充新测试点及其用例。
    """
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError):
        writer = lambda _: None

    trace = _GenerationTrace(writer, tool_call_id)
    stage = "preparing"

    def report(stage_name: str, **details) -> None:
        writer({"type": "test_case_progress", "tool_call_id": tool_call_id, "stage": stage_name, **details})

    def fail_trace(detail: str) -> None:
        stage_id = _PROGRESS_STAGE_IDS.get(stage)
        if stage_id:
            trace.fail_stage(stage_id, detail=detail)
        else:
            trace.fail_activity("plan", detail=detail)
        trace.emit_distribution()

    trace.record_activity("plan", kind="thinking", title="分析增量补漏需求", status="running")
    trace.emit_distribution()

    document = runtime.state.get("active_document")
    resolved_suite_id = (suite_id or "").strip() or _latest_suite_id(runtime)
    try:
        base_suite = store.get_suite(resolved_suite_id) if resolved_suite_id else None
    except CaseAgentError as exc:
        base_suite = None
        if suite_id.strip():
            trace.fail_activity("plan", detail=exc.message)
            trace.emit_distribution()
            report("failed", failed_stage=stage)
            return f"补漏失败（{exc.code}）：找不到指定套件，请先生成测试用例。", None
    if base_suite is None:
        trace.fail_activity("plan", detail="当前会话没有可补充的测试套件")
        trace.emit_distribution()
        report("failed", failed_stage=stage)
        return "当前会话还没有测试套件，请先基于需求文档生成测试用例，再进行增量补漏。", None
    if not document:
        trace.fail_activity("plan", detail="当前会话没有附加文档")
        trace.emit_distribution()
        report("failed", failed_stage=stage)
        return "当前会话没有附加需求文档，无法解析原文依据，请先上传文档。", None

    guidance = load_skill_guidance(skill_names)
    if guidance.applied_skills:
        labels = "、".join(guidance.display_names.get(name, name) for name in guidance.applied_skills)
        trace.record_activity(
            "skills",
            kind="thinking",
            title=f"已加载 QA 技能（{len(guidance.applied_skills)} 个）",
            status="done",
            detail=labels,
            badge={"text": "技能增强", "tone": "added"},
        )
        trace.emit_distribution()

    targets = [item.strip() for item in target_point_ids if isinstance(item, str) and item.strip()]
    trace.finish_activity(
        "plan",
        detail=(
            f"基线套件 {base_suite.suite_id} · "
            + (f"为 {len(targets)} 个测试点补充用例" if targets else f"围绕「{focus.strip()}」补充新测试点")
        ),
    )
    trace.emit_distribution()

    document_id = document.get("document_id", "")
    with bind_run_logging(
        tool_call_id,
        tool="supplement_test_cases",
        title=base_suite.title,
        stage="preparing",
    ):
        try:
            async with asyncio.timeout(GENERATE_TIMEOUT_SECONDS):
                stage = "parsing"
                set_log_stage(stage)
                trace.record_activity("parse", kind="parse", title="读取已解析文档", status="running", detail="正在准备原文依据")
                trace.start_stage("parse", current=0, total=1)
                trace.emit_distribution()
                metadata, parsed = await _load_parsed_document(document_id)
                trace.finish_activity("parse", detail="文档原文已就绪")
                trace.finish_stage("parse", current=1, total=1)
                trace.emit_distribution()

                stage = "analyzing"
                set_log_stage(stage)
                report(stage)

                async def generation_progress(event: dict) -> None:
                    nonlocal stage
                    if event["stage"] in {"analyzing", "generating"}:
                        stage = event["stage"]
                    await _relay_generation_progress(trace, report, event)

                if targets:
                    # 只为指定测试点补用例时没有分析阶段，直接把 analyze 标记为完成
                    trace.record_activity(
                        "analyze-targets",
                        kind="analyze",
                        title=f"定位 {len(targets)} 个目标测试点",
                        status="done",
                        badge={"text": f"{len(targets)} 个测试点", "tone": "neutral"},
                    )
                    trace.finish_stage("analyze", current=1, total=1)
                    trace.emit_distribution()
                    event_filter = lambda event: event["stage"] != "analyzing"  # noqa: E731
                else:
                    event_filter = lambda event: True  # noqa: E731

                async def filtered_progress(event: dict) -> None:
                    if event_filter(event):
                        await generation_progress(event)

                suite = await supplement_suite(
                    base_suite,
                    parsed_document=parsed,
                    target_point_ids=targets,
                    focus=focus.strip(),
                    suite_id=store.new_suite_id(),
                    model_id=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                    locale=locale,
                    skill_guidance=guidance,
                    progress=filtered_progress,
                )
                trace.apply_suite(suite)
                trace.emit_distribution()

                stage = "saving"
                set_log_stage(stage)
                report(stage)
                trace.record_activity("save", kind="save", title="保存合并后的测试套件", status="running", detail="正在保存新版本")
                trace.start_stage("save", current=0, total=1)
                trace.emit_distribution()
                store.save_suite(suite)
                audit = audit_test_suite(suite)
                trace.finish_activity(
                    "save",
                    detail=f"新增 {len(suite.cases) - len(base_suite.cases)} 条用例，质量分 {audit['quality_score']}，原套件保持不变",
                    badge={"text": f"质量分 {audit['quality_score']}", "tone": "added"},
                )
                trace.finish_stage("save", current=1, total=1)
                trace.emit_distribution()
            stage = "complete"
            run_log_store.finish_run(
                tool_call_id,
                status="completed",
                elapsed_ms=trace.elapsed_ms(),
            )
            report(stage)
            added_points = len(suite.points) - len(base_suite.points)
            added_cases = len(suite.cases) - len(base_suite.cases)
            summary = (
                f"已在基线套件上增量补漏：新增 {added_points} 个测试点、{added_cases} 条测试用例，"
                f"合并后共 {len(suite.points)} 个测试点、{len(suite.cases)} 条用例（新套件 {suite.suite_id}，原套件保持不变）。\n"
                + _summary(suite, audit)
            )
            return summary, _suite_artifact(suite, trace, audit)
        except CaseAgentError as exc:
            log_run_event(
                "supplement_failed",
                f"补漏失败（{exc.code}）：{exc.message}",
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
            fail_trace(exc.message)
            report("failed", failed_stage=stage)
            return f"补漏失败（{exc.code}）：{exc.message}", None
        except TimeoutError as exc:
            msg = "文档处理超时，请缩小补漏范围后重试。"
            log_run_event("supplement_timeout", msg, level="ERROR", stage=stage, exc=exc, error_code="job_timeout")
            run_log_store.finish_run(
                tool_call_id,
                status="error",
                elapsed_ms=trace.elapsed_ms(),
                failed_stage=stage,
                error_code="job_timeout",
                error_summary=msg,
            )
            fail_trace("文档处理超时，请按业务模块拆分后重试。")
            report("failed", failed_stage=stage)
            return f"补漏失败（job_timeout）：{msg}", None
        except Exception as exc:
            logger.exception("Test case supplementation failed")
            log_run_event(
                "supplement_internal_error",
                f"服务内部处理失败：{type(exc).__name__}",
                level="ERROR",
                stage=stage,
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
            fail_trace("服务内部处理失败，请查看运行日志后重试。")
            report("failed", failed_stage=stage)
            return "补漏失败（internal_error）：服务内部处理失败，请查看运行日志后重试。", None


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


def _latest_suite_id(runtime: ToolRuntime) -> str:
    messages = runtime.state.get("messages") or []
    for message in reversed(messages):
        if getattr(message, "type", None) != "tool":
            continue
        artifact = getattr(message, "artifact", None)
        if not isinstance(artifact, dict) or artifact.get("type") != "test_case_suite":
            continue
        suite_id = artifact.get("suite_id")
        if isinstance(suite_id, str) and suite_id.strip():
            return suite_id.strip()
    return ""


@tool
def audit_latest_suite(runtime: ToolRuntime, suite_id: str = "") -> str:
    """对测试套件执行确定性的静态质量体检并返回 JSON 报告。

    报告包含：测试点/用例规模、优先级与类别分布、待澄清问题、模糊预期精确位置、
    重复用例对、单点覆盖缺口（仅有 positive 的测试点）、空测试数据与假设标注占比、
    综合质量分（0–100）与 top_findings 摘要。
    suite_id 留空时自动定位当前会话最近一次生成的测试套件。
    仅由 qa-suite-review 与 qa-test-report 技能按需解锁调用。
    """
    resolved = (suite_id or "").strip() or _latest_suite_id(runtime)
    if not resolved:
        return "当前会话尚未生成测试套件。请先基于需求文档生成测试套件，或提供要评审的测试套件 ID。"
    try:
        suite = store.get_suite(resolved)
    except CaseAgentError as exc:
        return f"无法读取测试套件 {resolved}（{exc.code}）：{exc.message}"
    audit = audit_test_suite(suite)
    payload = {
        "suite_id": audit["suite_id"],
        "title": audit["title"],
        "generated_at": audit["generated_at"],
        "applied_skills": audit["applied_skills"],
        "point_count": audit["point_count"],
        "case_count": audit["case_count"],
        "question_count": audit["question_count"],
        "priority_counts": audit["priority_counts"],
        "priority_ratios": audit["priority_ratios"],
        "category_counts": audit["category_counts"],
        "category_ratios": audit["category_ratios"],
        "open_questions": audit["open_questions"],
        "quality_score": audit["quality_score"],
        "priority_health": audit["priority_health"],
        "vague_expectation_count": audit["vague_expectation_count"],
        "vague_expectation_case_count": audit["vague_expectation_case_count"],
        "vague_expectation_rate": audit["vague_expectation_rate"],
        "vague_examples": audit["vague_expectations"][:12],
        "duplicate_pair_count": audit["duplicate_pair_count"],
        "duplicate_examples": audit["duplicate_pairs"][:10],
        "duplicate_clusters": audit["duplicate_clusters"],
        "positive_only_point_ids": audit["positive_only_point_ids"],
        "uncovered_point_ids": audit["uncovered_point_ids"],
        "empty_test_data_count": audit["empty_test_data_count"],
        "empty_test_data_rate": audit["empty_test_data_rate"],
        "assumption_case_count": audit["assumption_case_count"],
        "assumption_case_rate": audit["assumption_case_rate"],
        "top_findings": audit["top_findings"][:10],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
