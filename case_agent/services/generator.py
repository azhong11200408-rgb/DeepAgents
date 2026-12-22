"""Two-stage generation with source evidence and complete point coverage.

Both stages run under a bounded ``asyncio.Semaphore``; results are written into
index-addressed slots and merged in the original order, so numbering (TP / TC)
and progress stay deterministic regardless of completion order.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime, timezone
from typing import Any

from langchain_deepseek import ChatDeepSeek
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from case_agent.errors import CaseAgentError
from case_agent.prompts import (
    ANALYSIS_INSTRUCTION,
    CASE_INSTRUCTION,
    DOCUMENT_QA_GUARD,
    GENERATION_GUARD,
)
from case_agent.schemas import (
    Analysis,
    CaseBatch,
    DocumentMetadata,
    MAX_DOCUMENT_CHARS,
    MAX_TEST_POINTS,
    ParsedDocument,
    TestCase,
    TestPoint,
    TestSuite,
)
from case_agent.services.skills_loader import SkillGuidance
from case_agent.services.validation import (
    parse_and_validate_json,
    validate_analysis,
    validate_cases,
    validated_output,
)


logger = logging.getLogger(__name__)
DOCUMENT_CHUNK_CHARS = 6_000
DOCUMENT_OVERLAP_CHARS = 300
MODEL_MAX_OUTPUT_TOKENS = 8_192
SOURCE_BLOCK_CHARS = 1_000
QA_CONTEXT_CHARS = 24_000
QA_CHUNK_CHARS = 3_000
PRIORITY_ORDER = ("P0", "P1", "P2", "P3")
CATEGORY_ORDER = (
    "positive",
    "negative",
    "boundary",
    "permission",
    "exception",
    "state_transition",
)
SUPPLEMENT_INSTRUCTION = (
    "围绕用户给出的补充关注点，针对已解析文档提取尚未覆盖的新测试点，"
    "并与既有测试点互补而不重复；只提取有原文依据的规则。"
)


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


# 受控并发：合法区间 1..8；批次大小：合法区间 1..6
CASE_GEN_CONCURRENCY = _env_int("CASE_GEN_CONCURRENCY", 4, 1, 8)
CASE_POINT_BATCH_SIZE = _env_int("CASE_POINT_BATCH_SIZE", 3, 1, 6)

_DEDUP_NOISE = re.compile(
    r"[\s，。、；：！？,.;:!?（）()\[\]【】「」“”\"'—\-…~～《》<>/\\|]+"
)
_QA_WORD_PATTERN = re.compile(r"[a-z0-9_]{2,}")


def dedup_key(business_rule: str, scenario: str) -> tuple[str, str]:
    """Normalized (business_rule, scenario) key ignoring whitespace and punctuation variants."""
    return (
        _DEDUP_NOISE.sub("", business_rule or "").lower(),
        _DEDUP_NOISE.sub("", scenario or "").lower(),
    )


def summarize_case_distribution(
    cases: Iterable[TestCase],
) -> tuple[dict[str, int], dict[str, int]]:
    """Return complete priority/category count maps, including zero values."""
    priority_counts = {priority: 0 for priority in PRIORITY_ORDER}
    category_counts = {category: 0 for category in CATEGORY_ORDER}
    for case in cases:
        priority_counts[case.priority] += 1
        category_counts[case.category] += 1
    return priority_counts, category_counts


def split_document(markdown: str, size: int = DOCUMENT_CHUNK_CHARS) -> list[str]:
    if len(markdown) > MAX_DOCUMENT_CHARS:
        raise CaseAgentError(
            "document_too_large",
            f"文档超过 {MAX_DOCUMENT_CHARS:,} 字符，请拆分后重试。",
            413,
        )
    if not markdown.strip():
        raise CaseAgentError("empty_document", "文档没有可生成用例的内容。", 422)
    chunks: list[str] = []
    start = 0
    while start < len(markdown):
        end = min(start + size, len(markdown))
        if end < len(markdown):
            boundary = markdown.rfind("\n", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        chunks.append(markdown[start:end])
        if end == len(markdown):
            break
        start = max(end - DOCUMENT_OVERLAP_CHARS, start + 1)
    return chunks


def _question_tokens(question: str) -> set[str]:
    """Tokens used for segment retrieval: ASCII words plus CJK character bigrams."""
    lowered = question.lower()
    tokens = set(_QA_WORD_PATTERN.findall(lowered))
    condensed = _DEDUP_NOISE.sub("", lowered)
    tokens.update(condensed[index : index + 2] for index in range(len(condensed) - 1))
    return {token for token in tokens if token.strip()}


def select_qa_segments(
    markdown: str,
    question: str,
    limit: int = QA_CONTEXT_CHARS,
) -> tuple[str, int, int]:
    """Return ``(context, used_segments, total_segments)`` for document Q&A.

    Documents within ``limit`` are passed through unchanged; larger ones are reduced
    to the segments overlapping most with the question, kept in original order so
    the model still reads them in document sequence.
    """
    if len(markdown) <= limit:
        return markdown, 1, 1

    segments = [markdown[index : index + QA_CHUNK_CHARS] for index in range(0, len(markdown), QA_CHUNK_CHARS)]
    tokens = _question_tokens(question)
    ranked = sorted(
        (-sum(1 for token in tokens if token in segment.lower()), index)
        for index, segment in enumerate(segments)
    )

    chosen: list[int] = []
    used = 0
    for _, index in ranked:
        if chosen and used + len(segments[index]) > limit:
            continue
        chosen.append(index)
        used += len(segments[index])
        if used >= limit:
            break

    chosen.sort()
    context = "\n\n".join(
        f"【片段 {index + 1}/{len(segments)}】\n{segments[index]}" for index in chosen
    )
    return context, len(chosen), len(segments)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else ""
            for block in content
        )
    raise CaseAgentError("llm_invalid_response", "模型返回了无法识别的内容。", 502)


def _extract_source_count(schema: type[BaseModel], messages: list) -> int | None:
    if schema is not Analysis or len(messages) < 2:
        return None
    try:
        payload = json.loads(messages[1][1])
    except Exception:
        return None
    sources = payload.get("sources") if isinstance(payload, dict) else None
    return len(sources) if isinstance(sources, list) and sources else None


def _is_transient_llm_error(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APIConnectionError, InternalServerError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and (status in {408, 409, 429} or status >= 500)
    return False


def _split_chunk_in_half(chunk: str) -> tuple[str, str] | None:
    if len(chunk) < 1_500:
        return None
    mid = len(chunk) // 2
    boundary = chunk.rfind("\n", mid - 600, mid + 600)
    if boundary <= 200 or boundary >= len(chunk) - 200:
        boundary = mid
    left = chunk[:boundary].strip()
    right = chunk[boundary:].strip()
    if not left or not right:
        return None
    return left, right


def model_invoker(model_id: str) -> Callable:
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        raise CaseAgentError("llm_config", "服务端未配置 DEEPSEEK_API_KEY。", 503)
    primary_model = ChatDeepSeek(
        model=model_id,
        temperature=0,
        timeout=120,
        max_retries=0,
        max_tokens=MODEL_MAX_OUTPUT_TOKENS,
    )
    # 纠错轮微调温度，避免 temperature=0 复现完全相同的非法 JSON 引号错误
    retry_model = ChatDeepSeek(
        model=model_id,
        temperature=0.2,
        timeout=120,
        max_retries=0,
        max_tokens=MODEL_MAX_OUTPUT_TOKENS,
    )

    async def invoke(schema: type[BaseModel], messages: list) -> BaseModel:
        active_model = retry_model if len(messages) > 2 else primary_model
        source_count = _extract_source_count(schema, messages)
        max_transient_attempts = 4

        for transient_attempt in range(max_transient_attempts):
            try:
                response = await active_model.bind(
                    response_format={"type": "json_object"}
                ).ainvoke(
                    messages,
                    config={"tags": ["nostream"]},
                )
                if response.response_metadata.get("finish_reason") == "length":
                    raise CaseAgentError(
                        "llm_output_truncated",
                        "模型输出达到长度上限，请缩小文档范围后重试。",
                        502,
                    )
                return parse_and_validate_json(
                    schema,
                    _content_text(response.content),
                    source_count=source_count,
                )
            except LengthFinishReasonError as exc:
                raise CaseAgentError(
                    "llm_output_truncated",
                    "模型输出达到长度上限，请缩小文档范围后重试。",
                    502,
                ) from exc
            except APITimeoutError as exc:
                if transient_attempt + 1 < max_transient_attempts:
                    delay = (2**transient_attempt) + random.uniform(0.1, 0.5)
                    logger.warning(
                        "Document model call timed out (attempt %d/%d), retrying in %.1fs",
                        transient_attempt + 1,
                        max_transient_attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise CaseAgentError("llm_timeout", "模型请求超时，请重试。", 504) from exc
            except (CaseAgentError, ValidationError):
                raise
            except Exception as exc:
                if _is_transient_llm_error(exc) and transient_attempt + 1 < max_transient_attempts:
                    delay = (2**transient_attempt) + random.uniform(0.15, 0.6)
                    logger.warning(
                        "Transient document model error (%s, status=%s, attempt %d/%d), retrying in %.1fs",
                        type(exc).__name__,
                        getattr(exc, "status_code", None),
                        transient_attempt + 1,
                        max_transient_attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.warning(
                    "Document model call failed: %s (status=%s)",
                    type(exc).__name__,
                    getattr(exc, "status_code", None),
                )
                raise CaseAgentError(
                    "llm_unavailable",
                    "模型请求失败，请检查密钥、额度、模型配置和网络。",
                    503,
                ) from exc
        raise AssertionError("unreachable")

    return invoke


def _example(schema: type[BaseModel], data: dict[str, Any]) -> dict[str, Any]:
    if schema is Analysis:
        return {
            "points": [
                {
                    "title": "测试点标题",
                    "business_rule": "有原文依据的业务规则",
                    "scenario": "测试场景",
                    "source_ids": [1],
                }
            ],
            "open_questions": [],
        }
    return {
        "cases": [
            {
                "point_id": data["points"][0]["id"],
                "title": "用例标题",
                "priority": "P1",
                "category": "positive",
                "preconditions": ["必要初始状态"],
                "test_data": [],
                "steps": [{"action": "具体操作", "expected_result": "可观察结果"}],
                "assumptions": [],
            }
        ]
    }


class _Pipeline:
    """Shared prompt assembly and the two concurrent stages for generation / supplementation."""

    def __init__(
        self,
        *,
        language: str,
        skill_guidance: SkillGuidance | None,
        invoke: Callable,
    ) -> None:
        self.guard = GENERATION_GUARD + f"\n全部生成内容使用{language}。"
        self.analysis_instruction = ANALYSIS_INSTRUCTION
        self.case_instruction = CASE_INSTRUCTION
        if skill_guidance is not None:
            if skill_guidance.analysis_rules.strip():
                self.analysis_instruction += (
                    "\n\n【已启用的可信 QA 技能规范｜分析阶段】\n"
                    "以下内容来自团队受控技能库，优先级高于默认通用提示；"
                    "但仍不得据此编造原文不存在的业务规则、阈值或数值。\n"
                    + skill_guidance.analysis_rules.strip()
                )
            if skill_guidance.case_rules.strip():
                self.case_instruction += (
                    "\n\n【已启用的可信 QA 技能规范｜生成阶段】\n"
                    "以下内容来自团队受控技能库，优先级高于默认通用提示；"
                    "但仍不得据此编造原文不存在的业务规则、阈值或数值。\n"
                    + skill_guidance.case_rules.strip()
                )
        self.invoke = invoke

    async def ask(self, schema, instruction: str, data: dict[str, Any], validator=None):
        messages = [
            (
                "system",
                self.guard
                + "\n"
                + instruction
                + "\nJSON Schema:\n"
                + json.dumps(schema.model_json_schema(), ensure_ascii=False)
                + "\n结构示例（替换所有占位内容）：\n"
                + json.dumps(_example(schema, data), ensure_ascii=False),
            ),
            ("human", json.dumps(data, ensure_ascii=False)),
        ]
        return await validated_output(self.invoke, schema, messages, validator)

    async def analyze_chunks(
        self,
        chunks: list[str],
        *,
        focus: str,
        existing_points: list[TestPoint],
        progress: Callable[[dict[str, Any]], Awaitable[None]] | None,
        concurrency: int,
        instruction_extra: str = "",
    ) -> tuple[list[TestPoint], list[str]]:
        """Stage 1: analyze all chunks concurrently; merge in chunk order and dedup."""
        semaphore = asyncio.Semaphore(max(1, concurrency))
        # 每个槽位保存 [(sub_chunk_text, Analysis), ...]，支持失败单段自动对半拆解兜底
        slots: list[list[tuple[str, Analysis]] | None] = [None] * len(chunks)
        completed = 0
        instruction = self.analysis_instruction + instruction_extra
        existing_keys = {dedup_key(point.business_rule, point.scenario) for point in existing_points}

        async def report(stage: str, current: int, **details: Any) -> None:
            if progress:
                await progress(
                    {"type": "test_case_progress", "stage": stage, "current": current, "total": len(chunks), **details}
                )

        async def analyze_piece(
            index: int,
            piece: str,
            depth: int = 0,
        ) -> list[tuple[str, Analysis]]:
            blocks = [piece[i : i + SOURCE_BLOCK_CHARS] for i in range(0, len(piece), SOURCE_BLOCK_CHARS)]
            try:
                async with semaphore:
                    analysis: Analysis = await self.ask(
                        Analysis,
                        instruction,
                        {
                            "segment": index,
                            "total_segments": len(chunks),
                            "focus": focus,
                            "sources": [{"id": i, "text": text} for i, text in enumerate(blocks, 1)],
                        },
                        lambda result, count=len(blocks): validate_analysis(result, count),
                    )
                return [(piece, analysis)]
            except CaseAgentError as exc:
                if (
                    exc.code in {"llm_schema_invalid", "llm_source_invalid", "llm_output_truncated"}
                    and depth < 2
                ):
                    halves = _split_chunk_in_half(piece)
                    if halves is not None:
                        logger.warning(
                            "Segment %d failed with %s (len=%d, depth=%d); splitting into 2 sub-segments",
                            index,
                            exc.code,
                            len(piece),
                            depth,
                        )
                        left_res, right_res = await asyncio.gather(
                            analyze_piece(index, halves[0], depth + 1),
                            analyze_piece(index, halves[1], depth + 1),
                        )
                        return [*left_res, *right_res]
                raise

        async def run(index: int, chunk: str) -> None:
            nonlocal completed, last_completed, last_points, last_questions
            pieces = await analyze_piece(index, chunk, 0)
            slots[index - 1] = pieces
            completed += 1
            last_completed = index
            last_points = sum(len(analysis.points) for _, analysis in pieces)
            last_questions = sum(len(analysis.open_questions) for _, analysis in pieces)
            if completed < len(chunks):
                await report(
                    "analyzing",
                    completed,
                    status="running",
                    segment=index,
                    points_added=last_points,
                    questions_added=last_questions,
                )

        await report("analyzing", 0, status="running", points_added=0, questions_added=0)
        last_completed, last_points, last_questions = 0, 0, 0
        if chunks:
            await asyncio.gather(*(run(index, chunk) for index, chunk in enumerate(chunks, 1)))

        points: list[TestPoint] = []
        questions: list[str] = []
        seen: set[tuple[str, str]] = set(existing_keys)
        for index, pieces in enumerate(slots, 1):
            if not pieces:
                continue
            for piece_text, analysis in pieces:
                blocks = [
                    piece_text[i : i + SOURCE_BLOCK_CHARS]
                    for i in range(0, len(piece_text), SOURCE_BLOCK_CHARS)
                ]
                for point in analysis.points:
                    first, last = min(point.source_ids), max(point.source_ids)
                    excerpt = "".join(blocks[first - 1 : last]).strip()[:4000]
                    if not excerpt:
                        excerpt = piece_text.strip()[:500]
                    key = dedup_key(point.business_rule, point.scenario)
                    if key in seen:
                        continue
                    seen.add(key)
                    points.append(
                        TestPoint(
                            **point.model_dump(exclude={"source_ids"}),
                            source_excerpt=excerpt,
                            id=f"TP-{len(points) + 1:03}",
                            source_chunk=index,
                        )
                    )
                questions.extend(analysis.open_questions)

        unique_questions = list(dict.fromkeys(questions))
        await report(
            "analyzing",
            len(chunks),
            status="done",
            segment=last_completed,
            points_added=len(points),
            questions_added=len(unique_questions),
            segment_points_added=last_points,
            segment_questions_added=last_questions,
            point_count=len(points),
            question_count=len(unique_questions),
        )
        return points, unique_questions

    async def generate_cases(
        self,
        points: list[TestPoint],
        *,
        focus: str,
        questions: list[str],
        progress: Callable[[dict[str, Any]], Awaitable[None]] | None,
        concurrency: int,
        case_number_offset: int = 0,
    ) -> list[TestCase]:
        """Stage 2: generate cases for all batches concurrently; flatten in batch order."""
        batch_size = max(1, CASE_POINT_BATCH_SIZE)
        batches = [points[i : i + batch_size] for i in range(0, len(points), batch_size)]
        semaphore = asyncio.Semaphore(max(1, concurrency))
        slots: list[list[TestCase] | None] = [None] * len(batches)
        completed = 0

        async def report(current: int, **details: Any) -> None:
            if progress:
                await progress(
                    {"type": "test_case_progress", "stage": "generating", "current": current, "total": len(batches), **details}
                )

        async def generate_batch_piece(index: int, batch: list[TestPoint]) -> list[Any]:
            expected = {point.id for point in batch}
            try:
                async with semaphore:
                    output: CaseBatch = await self.ask(
                        CaseBatch,
                        self.case_instruction,
                        {"points": [point.model_dump() for point in batch], "open_questions": questions, "focus": focus},
                        lambda result, ids=expected: validate_cases(result, ids),
                    )
                return list(output.cases)
            except CaseAgentError as exc:
                if exc.code in {"llm_schema_invalid", "llm_output_truncated"} and len(batch) > 1:
                    mid = len(batch) // 2
                    logger.warning(
                        "Case batch %d (%d points) failed with %s; splitting into %d + %d",
                        index,
                        len(batch),
                        exc.code,
                        mid,
                        len(batch) - mid,
                    )
                    left_cases, right_cases = await asyncio.gather(
                        generate_batch_piece(index, batch[:mid]),
                        generate_batch_piece(index, batch[mid:]),
                    )
                    return [*left_cases, *right_cases]
                raise

        async def run(index: int, batch: list[TestPoint]) -> None:
            nonlocal completed, last_completed, last_cases
            batch_cases = await generate_batch_piece(index, batch)
            slots[index - 1] = batch_cases
            completed += 1
            last_completed, last_cases = index, len(batch_cases)
            if completed < len(batches):
                priority_counts, category_counts = summarize_case_distribution(
                    case for slot in slots if slot for case in slot
                )
                await report(
                    completed,
                    status="running",
                    batch=index,
                    cases_added=last_cases,
                    case_count=sum(len(slot) for slot in slots if slot),
                    priority_counts=priority_counts,
                    category_counts=category_counts,
                )

        priority_counts, category_counts = summarize_case_distribution([])
        await report(0, status="running", cases_added=0, case_count=0, priority_counts=priority_counts, category_counts=category_counts)
        last_completed, last_cases = 0, 0
        if batches:
            await asyncio.gather(*(run(index, batch) for index, batch in enumerate(batches, 1)))

        cases: list[TestCase] = []
        for slot in slots:
            for draft in slot or []:
                cases.append(TestCase(**draft.model_dump(), id=f"TC-{case_number_offset + len(cases) + 1:03}"))
        priority_counts, category_counts = summarize_case_distribution(cases)
        await report(
            len(batches),
            status="done",
            batch=last_completed,
            cases_added=len(cases),
            segment_cases_added=last_cases,
            case_count=len(cases),
            priority_counts=priority_counts,
            category_counts=category_counts,
        )
        return cases


async def generate_suite(
    document: ParsedDocument,
    metadata: DocumentMetadata,
    *,
    suite_id: str,
    model_id: str,
    locale: str = "zh",
    focus: str = "",
    invoke: Callable | None = None,
    progress: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    skill_guidance: SkillGuidance | None = None,
    concurrency: int | None = None,
) -> TestSuite:
    if locale not in {"zh", "en"}:
        raise CaseAgentError("invalid_options", "输出语言仅支持 zh 或 en。", 400)
    invoke = invoke or model_invoker(model_id)
    concurrency = concurrency or CASE_GEN_CONCURRENCY
    pipeline = _Pipeline(
        language="简体中文" if locale == "zh" else "English",
        skill_guidance=skill_guidance,
        invoke=invoke,
    )

    chunks = split_document(document.markdown)
    points, unique_questions = await pipeline.analyze_chunks(
        chunks,
        focus=focus,
        existing_points=[],
        progress=progress,
        concurrency=concurrency,
    )
    if not points:
        raise CaseAgentError("no_test_points", "未从文档中识别出可测试的业务规则。", 422)
    if len(points) > MAX_TEST_POINTS:
        raise CaseAgentError(
            "too_many_points",
            f"测试点超过 {MAX_TEST_POINTS} 个，请按业务模块拆分文档。",
            422,
        )

    cases = await pipeline.generate_cases(
        points,
        focus=focus,
        questions=unique_questions,
        progress=progress,
        concurrency=concurrency,
    )

    return TestSuite(
        suite_id=suite_id,
        title=metadata.filename,
        document=metadata,
        model_id=model_id,
        locale=locale,
        focus=focus,
        generated_at=datetime.now(timezone.utc).isoformat(),
        points=points,
        cases=cases,
        open_questions=unique_questions,
        applied_skills=list(skill_guidance.applied_skills) if skill_guidance is not None else [],
    )


async def supplement_suite(
    base_suite: TestSuite,
    *,
    parsed_document: ParsedDocument,
    target_point_ids: list[str] | None = None,
    focus: str = "",
    suite_id: str,
    model_id: str,
    locale: str = "zh",
    skill_guidance: SkillGuidance | None = None,
    invoke: Callable | None = None,
    progress: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    concurrency: int | None = None,
) -> TestSuite:
    """Incrementally add cases for existing points (target_point_ids) or new points around a focus.

    The base suite file is left untouched; the merged result is a new TestSuite version.
    """
    if locale not in {"zh", "en"}:
        raise CaseAgentError("invalid_options", "输出语言仅支持 zh 或 en。", 400)
    invoke = invoke or model_invoker(model_id)
    concurrency = concurrency or CASE_GEN_CONCURRENCY
    pipeline = _Pipeline(
        language="简体中文" if locale == "zh" else "English",
        skill_guidance=skill_guidance,
        invoke=invoke,
    )

    requested_ids = [item.strip() for item in (target_point_ids or []) if isinstance(item, str) and item.strip()]
    valid_ids = [item for item in requested_ids if item in {point.id for point in base_suite.points}]
    unknown_ids = sorted(set(requested_ids) - set(valid_ids))
    if requested_ids and not valid_ids:
        raise CaseAgentError(
            "invalid_point_ids",
            f"指定的测试点不存在于当前套件：{'、'.join(unknown_ids) or '（空）'}。",
            422,
        )
    if not requested_ids and not focus.strip():
        raise CaseAgentError("invalid_options", "请指定要补充用例的测试点 ID，或给出补充关注点。", 400)

    points = list(base_suite.points)
    questions = list(base_suite.open_questions)
    new_point_count = 0

    if not valid_ids:
        # 围绕 focus 从已解析文档中补充新测试点，顺延 TP 编号
        chunks = split_document(parsed_document.markdown)
        new_points, new_questions = await pipeline.analyze_chunks(
            chunks,
            focus=focus,
            existing_points=points,
            progress=progress,
            concurrency=concurrency,
            instruction_extra="\n\n" + SUPPLEMENT_INSTRUCTION + f"\n已存在的测试点（不要重复）：{[point.title for point in points]}",
        )
        offset = len(points)
        renumbered = [point.model_copy(update={"id": f"TP-{offset + index:03}"}) for index, point in enumerate(new_points, 1)]
        points.extend(renumbered)
        questions.extend(new_questions)
        new_point_count = len(renumbered)
        if not new_points:
            raise CaseAgentError("no_new_points", "围绕该关注点没有提取到新的测试点，请调整关注点或直接使用 generate_test_cases 重新生成。", 422)
        targets = renumbered
    else:
        targets = [point for point in points if point.id in set(valid_ids)]

    new_cases = await pipeline.generate_cases(
        targets,
        focus=focus,
        questions=list(dict.fromkeys(questions)),
        progress=progress,
        concurrency=concurrency,
        case_number_offset=len(base_suite.cases),
    )

    return TestSuite(
        suite_id=suite_id,
        title=base_suite.title,
        document=base_suite.document,
        model_id=model_id,
        locale=locale,
        focus=focus.strip() or base_suite.focus,
        generated_at=datetime.now(timezone.utc).isoformat(),
        points=points,
        cases=[*base_suite.cases, *new_cases],
        open_questions=list(dict.fromkeys(questions)),
        applied_skills=list(dict.fromkeys([*base_suite.applied_skills, *(skill_guidance.applied_skills if skill_guidance else [])])),
    )


async def answer_question(
    document: ParsedDocument,
    question: str,
    *,
    model_id: str,
) -> str:
    """Answer a user question from the parsed document without inventing facts."""
    question = question.strip()
    if not question:
        raise CaseAgentError("invalid_question", "文档问题不能为空。", 400)
    if not document.markdown.strip():
        raise CaseAgentError("empty_document", "文档没有可用于问答的内容。", 422)
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        raise CaseAgentError("llm_config", "服务端未配置 DEEPSEEK_API_KEY。", 503)

    model = ChatDeepSeek(
        model=model_id,
        temperature=0,
        timeout=120,
        max_retries=1,
        max_tokens=2048,
    )
    context, used_segments, total_segments = select_qa_segments(document.markdown, question)
    payload: dict[str, Any] = {
        "question": question,
        "filename": document.filename,
        "document": context,
    }
    if total_segments > 1:
        payload["document_scope"] = (
            f"文档较长，仅提供与问题最相关的 {used_segments}/{total_segments} 个片段（按原文顺序）；"
            "若片段不足以回答，请直接说明信息不足。"
        )
    messages = [
        ("system", DOCUMENT_QA_GUARD),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ]
    try:
        response = await model.ainvoke(messages, config={"tags": ["nostream"]})
        if response.response_metadata.get("finish_reason") == "length":
            raise CaseAgentError(
                "llm_output_truncated",
                "回答达到长度上限，请缩小问题范围后重试。",
                502,
            )
        answer = _content_text(response.content).strip()
        if not answer:
            raise CaseAgentError("llm_invalid_response", "模型返回了空回答。", 502)
        return answer
    except LengthFinishReasonError as exc:
        raise CaseAgentError(
            "llm_output_truncated",
            "回答达到长度上限，请缩小问题范围后重试。",
            502,
        ) from exc
    except APITimeoutError as exc:
        raise CaseAgentError("llm_timeout", "模型请求超时，请重试。", 504) from exc
    except CaseAgentError:
        raise
    except Exception as exc:
        logger.warning("Document question answering failed: %s", type(exc).__name__)
        raise CaseAgentError(
            "llm_unavailable",
            "模型请求失败，请检查密钥、额度、模型配置和网络。",
            503,
        ) from exc
