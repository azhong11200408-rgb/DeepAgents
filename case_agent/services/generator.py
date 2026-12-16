"""Two-stage generation with source evidence and complete point coverage."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime, timezone
from typing import Any

from langchain_deepseek import ChatDeepSeek
from openai import APITimeoutError, LengthFinishReasonError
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
from case_agent.services.validation import (
    validate_analysis,
    validate_cases,
    validated_output,
)


logger = logging.getLogger(__name__)
DOCUMENT_CHUNK_CHARS = 6_000
DOCUMENT_OVERLAP_CHARS = 300
CASE_POINT_BATCH_SIZE = 2
MODEL_MAX_OUTPUT_TOKENS = 8_192
SOURCE_BLOCK_CHARS = 1_000
PRIORITY_ORDER = ("P0", "P1", "P2", "P3")
CATEGORY_ORDER = (
    "positive",
    "negative",
    "boundary",
    "permission",
    "exception",
    "state_transition",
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
        raise CaseAgentError("document_too_large", "文档超过 96,000 字符，请拆分后重试。", 413)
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


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else ""
            for block in content
        )
    raise CaseAgentError("llm_invalid_response", "模型返回了无法识别的内容。", 502)


def model_invoker(model_id: str) -> Callable:
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        raise CaseAgentError("llm_config", "服务端未配置 DEEPSEEK_API_KEY。", 503)
    model = ChatDeepSeek(
        model=model_id,
        temperature=0,
        timeout=120,
        max_retries=1,
        max_tokens=MODEL_MAX_OUTPUT_TOKENS,
    )

    async def invoke(schema: type[BaseModel], messages: list) -> BaseModel:
        try:
            response = await model.bind(response_format={"type": "json_object"}).ainvoke(
                messages,
                config={"tags": ["nostream"]},
            )
            if response.response_metadata.get("finish_reason") == "length":
                raise CaseAgentError(
                    "llm_output_truncated",
                    "模型输出达到长度上限，请缩小文档范围后重试。",
                    502,
                )
            return schema.model_validate_json(_content_text(response.content))
        except LengthFinishReasonError as exc:
            raise CaseAgentError(
                "llm_output_truncated",
                "模型输出达到长度上限，请缩小文档范围后重试。",
                502,
            ) from exc
        except APITimeoutError as exc:
            raise CaseAgentError("llm_timeout", "模型请求超时，请重试。", 504) from exc
        except (CaseAgentError, ValidationError):
            raise
        except Exception as exc:
            logger.warning("Document model call failed: %s", type(exc).__name__)
            raise CaseAgentError(
                "llm_unavailable",
                "模型请求失败，请检查密钥、额度、模型配置和网络。",
                503,
            ) from exc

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
) -> TestSuite:
    if locale not in {"zh", "en"}:
        raise CaseAgentError("invalid_options", "输出语言仅支持 zh 或 en。", 400)
    invoke = invoke or model_invoker(model_id)
    language = "简体中文" if locale == "zh" else "English"
    guard = GENERATION_GUARD + f"\n全部生成内容使用{language}。"

    async def ask(schema, instruction: str, data: dict[str, Any], validator=None):
        messages = [
            (
                "system",
                guard
                + "\n"
                + instruction
                + "\nJSON Schema:\n"
                + json.dumps(schema.model_json_schema(), ensure_ascii=False)
                + "\n结构示例（替换所有占位内容）：\n"
                + json.dumps(_example(schema, data), ensure_ascii=False),
            ),
            ("human", json.dumps(data, ensure_ascii=False)),
        ]
        return await validated_output(invoke, schema, messages, validator)

    async def report(
        stage: str,
        current: int,
        total: int,
        **details: Any,
    ) -> None:
        if progress:
            await progress(
                {
                    "type": "test_case_progress",
                    "stage": stage,
                    "current": current,
                    "total": total,
                    **details,
                }
            )

    points: list[TestPoint] = []
    questions: list[str] = []
    seen: set[tuple[str, str]] = set()
    chunks = split_document(document.markdown)
    for index, chunk in enumerate(chunks, 1):
        points_before = len(points)
        questions_before = len(dict.fromkeys(questions))
        await report(
            "analyzing",
            index,
            len(chunks),
            status="running",
            points_added=0,
            questions_added=0,
            point_count=points_before,
            question_count=questions_before,
        )
        blocks = [chunk[i : i + SOURCE_BLOCK_CHARS] for i in range(0, len(chunk), SOURCE_BLOCK_CHARS)]
        analysis: Analysis = await ask(
            Analysis,
            ANALYSIS_INSTRUCTION,
            {
                "segment": index,
                "total_segments": len(chunks),
                "focus": focus,
                "sources": [{"id": i, "text": text} for i, text in enumerate(blocks, 1)],
            },
            lambda result, count=len(blocks): validate_analysis(result, count),
        )
        for point in analysis.points:
            first, last = min(point.source_ids), max(point.source_ids)
            excerpt = "".join(blocks[first - 1 : last]).strip()
            key = (point.business_rule, point.scenario)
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
        unique_so_far = list(dict.fromkeys(questions))
        await report(
            "analyzing",
            index,
            len(chunks),
            status="done",
            points_added=len(points) - points_before,
            questions_added=len(unique_so_far) - questions_before,
            point_count=len(points),
            question_count=len(unique_so_far),
        )

    if not points:
        raise CaseAgentError("no_test_points", "未从文档中识别出可测试的业务规则。", 422)
    if len(points) > MAX_TEST_POINTS:
        raise CaseAgentError("too_many_points", "测试点超过 80 个，请按业务模块拆分文档。", 422)

    cases: list[TestCase] = []
    batches = [points[i : i + CASE_POINT_BATCH_SIZE] for i in range(0, len(points), CASE_POINT_BATCH_SIZE)]
    unique_questions = list(dict.fromkeys(questions))
    for index, batch in enumerate(batches, 1):
        priority_counts, category_counts = summarize_case_distribution(cases)
        await report(
            "generating",
            index,
            len(batches),
            status="running",
            cases_added=0,
            case_count=len(cases),
            priority_counts=priority_counts,
            category_counts=category_counts,
        )
        expected = {point.id for point in batch}
        output: CaseBatch = await ask(
            CaseBatch,
            CASE_INSTRUCTION,
            {
                "points": [point.model_dump() for point in batch],
                "open_questions": unique_questions,
                "focus": focus,
            },
            lambda result, ids=expected: validate_cases(result, ids),
        )
        base = len(cases)
        cases.extend(
            TestCase(**case.model_dump(), id=f"TC-{base + offset:03}")
            for offset, case in enumerate(output.cases, 1)
        )
        priority_counts, category_counts = summarize_case_distribution(cases)
        await report(
            "generating",
            index,
            len(batches),
            status="done",
            cases_added=len(output.cases),
            case_count=len(cases),
            priority_counts=priority_counts,
            category_counts=category_counts,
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
    messages = [
        ("system", DOCUMENT_QA_GUARD),
        (
            "human",
            json.dumps(
                {
                    "question": question,
                    "filename": document.filename,
                    "document": document.markdown,
                },
                ensure_ascii=False,
            ),
        ),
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
