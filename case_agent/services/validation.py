"""Schema, source-reference and point-coverage validation with sanitization and self-correction."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from case_agent.errors import CaseAgentError
from case_agent.schemas import Analysis, CaseBatch


logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_MAX_TEXT_LEN = 4000
_MAX_ANALYSIS_POINTS = 50
_MAX_OPEN_QUESTIONS = 30
_MAX_CASE_BATCH = 50
_MAX_LIST_ITEMS = 15
_MAX_STEPS = 20


class OutputIssue(Exception):
    def __init__(self, code: str, details: dict[str, Any]) -> None:
        super().__init__(code)
        self.code = code
        self.details = details


def _extract_json_text(raw: str) -> str:
    text = (raw or "").strip()
    fence = _CODE_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    if text and not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    return text


def _clean_text(value: Any, *, max_len: int = _MAX_TEXT_LEN) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    return text[:max_len] if len(text) > max_len else text


def _clean_text_list(
    value: Any,
    *,
    max_items: int,
    fallback: list[str] | None = None,
) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = []
    cleaned = [text for item in items if (text := _clean_text(item))]
    if not cleaned and fallback is not None:
        return list(fallback)
    return cleaned[:max_items]


def _normalize_source_ids(raw_ids: Any, source_count: int | None) -> list[int]:
    if isinstance(raw_ids, (int, str)) and not isinstance(raw_ids, bool):
        candidates = [raw_ids]
    elif isinstance(raw_ids, list):
        candidates = raw_ids
    else:
        return []

    parsed: list[int] = []
    for item in candidates:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            parsed.append(item)
        elif isinstance(item, str) and item.strip().isdigit():
            parsed.append(int(item.strip()))

    unique_sorted = sorted(set(parsed))
    if not unique_sorted:
        return []

    if source_count is not None and source_count > 0:
        in_range = [sid for sid in unique_sorted if 1 <= sid <= source_count]
        if not in_range:
            # 全部越界时保留原始越界值，让 validate_analysis 捕获并触发模型纠错
            return unique_sorted[:4]
        first = in_range[0]
        max_end = min(in_range[-1], first + 3)
        return [sid for sid in in_range if sid <= max_end][:4]

    positive = [sid for sid in unique_sorted if sid >= 1]
    if not positive:
        return unique_sorted[:4]
    first = positive[0]
    return [sid for sid in positive if sid <= first + 3][:4]


def _sanitize_analysis_dict(data: dict[str, Any], source_count: int | None) -> dict[str, Any]:
    raw_points = data.get("points")
    cleaned_points: list[dict[str, Any]] = []
    if isinstance(raw_points, list):
        for item in raw_points[:_MAX_ANALYSIS_POINTS]:
            if not isinstance(item, dict):
                continue
            cleaned_points.append(
                {
                    "title": _clean_text(item.get("title")),
                    "business_rule": _clean_text(item.get("business_rule")),
                    "scenario": _clean_text(item.get("scenario")),
                    "source_ids": _normalize_source_ids(item.get("source_ids"), source_count),
                }
            )
    return {
        "points": cleaned_points,
        "open_questions": _clean_text_list(
            data.get("open_questions"),
            max_items=_MAX_OPEN_QUESTIONS,
        ),
    }


def _sanitize_case_batch_dict(data: dict[str, Any]) -> dict[str, Any]:
    raw_cases = data.get("cases")
    cleaned_cases: list[dict[str, Any]] = []
    if isinstance(raw_cases, list):
        for item in raw_cases[:_MAX_CASE_BATCH]:
            if not isinstance(item, dict):
                continue
            raw_steps = item.get("steps")
            cleaned_steps: list[dict[str, str]] = []
            if isinstance(raw_steps, list):
                for step in raw_steps[:_MAX_STEPS]:
                    if not isinstance(step, dict):
                        continue
                    action = _clean_text(step.get("action"))
                    expected = _clean_text(step.get("expected_result"))
                    if not action and not expected:
                        continue
                    cleaned_steps.append(
                        {
                            "action": action,
                            "expected_result": expected,
                        }
                    )
            priority = _clean_text(item.get("priority")).upper()
            category = _clean_text(item.get("category")).lower()
            cleaned_cases.append(
                {
                    "point_id": _clean_text(item.get("point_id")),
                    "title": _clean_text(item.get("title")),
                    "priority": priority,
                    "category": category,
                    "preconditions": _clean_text_list(
                        item.get("preconditions"),
                        max_items=_MAX_LIST_ITEMS,
                        fallback=["无"],
                    ),
                    "test_data": _clean_text_list(
                        item.get("test_data"),
                        max_items=_MAX_LIST_ITEMS,
                    ),
                    "steps": cleaned_steps,
                    "assumptions": _clean_text_list(
                        item.get("assumptions"),
                        max_items=_MAX_LIST_ITEMS,
                    ),
                }
            )
    return {"cases": cleaned_cases}


def parse_and_validate_json(
    schema: type[BaseModel],
    raw_text: str,
    *,
    source_count: int | None = None,
) -> BaseModel:
    """Clean benign LLM JSON formatting quirks before strict Pydantic validation."""
    text = _extract_json_text(raw_text)
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        repaired = _TRAILING_COMMA_RE.sub(r"\1", text)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            # 交由 Pydantic 抛出标准 json_invalid ValidationError，进入模型自我纠错
            return schema.model_validate_json(text)

    if isinstance(parsed, dict):
        if schema is Analysis:
            parsed = _sanitize_analysis_dict(parsed, source_count)
        elif schema is CaseBatch:
            parsed = _sanitize_case_batch_dict(parsed)
    return schema.model_validate(parsed)


def schema_issue(error: ValidationError) -> OutputIssue:
    issues = []
    for item in error.errors(include_input=False, include_context=True, include_url=False)[:12]:
        # 仅保留 Pydantic Schema 自身字段名与数组下标，不回传用户输入内容，便于模型精准纠错
        path = ".".join(str(part) for part in item["loc"]) or "$"
        issues.append(
            {
                "path": path,
                "type": item["type"],
                "msg": str(item.get("msg", ""))[:160],
            }
        )
    return OutputIssue("llm_schema_invalid", {"issues": issues})


def validate_analysis(analysis, source_count: int) -> None:
    invalid = []
    for index, point in enumerate(analysis.points):
        first, last = min(point.source_ids), max(point.source_ids)
        if first < 1 or last > source_count or last - first >= 4:
            invalid.append(index)
    if invalid:
        raise OutputIssue(
            "llm_source_invalid",
            {
                "point_indices": invalid,
                "allowed_source_ids": list(range(1, source_count + 1)),
                "max_span_blocks": 4,
            },
        )


def validate_cases(output, required_ids: set[str]) -> None:
    actual = {case.point_id for case in output.cases}
    if actual != required_ids:
        raise OutputIssue(
            "llm_coverage_invalid",
            {
                "required_point_ids": sorted(required_ids),
                "missing_point_ids": sorted(required_ids - actual),
                "unexpected_point_ids": sorted(actual - required_ids),
            },
        )


async def validated_output(
    invoke: Callable,
    schema: type[BaseModel],
    messages: list,
    validate: Callable[[Any], None] | None = None,
    *,
    max_attempts: int = 3,
):
    original = list(messages)
    attempts = max(1, max_attempts)
    try:
        async with asyncio.timeout(300):
            for attempt in range(attempts):
                try:
                    answer = schema.model_validate(await invoke(schema, messages))
                    if validate:
                        validate(answer)
                    return answer
                except ValidationError as exc:
                    issue = schema_issue(exc)
                except OutputIssue as exc:
                    issue = exc
                logger.warning(
                    "Generation validation failed: schema=%s attempt=%d/%d code=%s details=%s",
                    schema.__name__,
                    attempt + 1,
                    attempts,
                    issue.code,
                    json.dumps(issue.details, ensure_ascii=False)[:400],
                )
                if attempt + 1 >= attempts:
                    raise CaseAgentError(
                        issue.code,
                        "模型输出未通过结构或覆盖率校验，请重试或缩小文档范围。",
                        502,
                    )
                correction = {"code": issue.code, **issue.details}
                extra_hint = ""
                if issue.code == "llm_schema_invalid" and any(
                    item.get("type") == "json_invalid"
                    for item in issue.details.get("issues", [])
                ):
                    extra_hint = (
                        "上次输出存在非法 JSON 语法（通常是字符串内的英文双引号未转义或尾部多余逗号）。"
                        "请严格输出合法 JSON：所有字符串内部的双引号必须转义为 \\\"，适当精简描述长度。"
                    )
                elif issue.code == "llm_source_invalid":
                    extra_hint = (
                        "每个测试点的 source_ids 只能从 allowed_source_ids 中选择 1–4 个连续整数，"
                        "且最大值与最小值之差必须小于 4。"
                    )
                messages = [
                    *original,
                    (
                        "human",
                        "重新生成同一输入的完整 JSON 对象，纠正以下校验错误。"
                        "遵守原 JSON Schema，保留有依据的需求，覆盖所有必需的 point_id。"
                        "不要返回补丁或 JSON Schema。"
                        + extra_hint
                        + "校验反馈："
                        + json.dumps(correction, ensure_ascii=False),
                    ),
                ]
    except TimeoutError as exc:
        raise CaseAgentError("llm_timeout", "模型生成超时，请重试或拆分文档。", 504) from exc
    raise AssertionError("unreachable")
