"""Schema, source-reference and point-coverage validation with one correction."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from case_agent.errors import CaseAgentError


logger = logging.getLogger(__name__)


class OutputIssue(Exception):
    def __init__(self, code: str, details: dict[str, Any]) -> None:
        super().__init__(code)
        self.code = code
        self.details = details


def schema_issue(error: ValidationError) -> OutputIssue:
    issues = []
    for item in error.errors(include_input=False, include_context=True, include_url=False)[:12]:
        path = ".".join(str(part) if isinstance(part, int) else "<field>" for part in item["loc"]) or "$"
        issues.append({"path": path, "type": item["type"]})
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
):
    original = list(messages)
    try:
        async with asyncio.timeout(300):
            for attempt in range(2):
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
                    "Generation validation failed: schema=%s attempt=%d code=%s",
                    schema.__name__,
                    attempt + 1,
                    issue.code,
                )
                if attempt:
                    raise CaseAgentError(
                        issue.code,
                        "模型输出未通过结构或覆盖率校验，请重试或缩小文档范围。",
                        502,
                    )
                correction = {"code": issue.code, **issue.details}
                messages = [
                    *original,
                    (
                        "human",
                        "重新生成同一输入的完整 JSON 对象，纠正以下校验错误。"
                        "遵守原 JSON Schema，保留有依据的需求，覆盖所有必需的 point_id。"
                        "不要返回补丁或 JSON Schema。校验反馈："
                        + json.dumps(correction, ensure_ascii=False),
                    ),
                ]
    except TimeoutError as exc:
        raise CaseAgentError("llm_timeout", "模型生成超时，请重试或拆分文档。", 504) from exc
    raise AssertionError("unreachable")
