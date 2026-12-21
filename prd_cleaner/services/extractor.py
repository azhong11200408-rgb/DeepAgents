"""High-throughput concurrent Stage-2 page extractor.

Replaces the per-page DeepAgents subagent loop (which paid 2+ multimodal round
trips per page + LangGraph checkpointing of multi-MB PNGs) with a bounded
``asyncio.Semaphore`` pipeline:

* 1 LLM call per page (inline cleaned page text + compressed JPEG in one turn).
* Conservative text fast-path: pure text/table pages use the fast text model;
  any page with screenshots, diagrams, arrows, or sparse/garbled text always
  uses the multimodal vision model.
* Automatic ``enable_thinking=False`` for thinking-by-default vision models
  (e.g. Qwen3 Omni/VL) with runtime fallback if a provider rejects the parameter.
* Per-page disk cache (resume-safe) + isolated per-page 429 exponential backoff.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError, BadRequestError, InternalServerError, RateLimitError
from pydantic import ValidationError

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.prompts import EXTRACTOR_GUARD, EXTRACTOR_PROMPT
from prd_cleaner.schemas import MAX_PAGE_TEXT_CHARS, PageCard, PageEntry, PageManifest
from prd_cleaner.services.local_parser import compress_page_image
from prd_cleaner.services.storage import PrdStore


logger = logging.getLogger(__name__)

DEFAULT_EXTRACT_CONCURRENCY = 6
DEFAULT_VISION_MODEL = "gpt-4o"
DEFAULT_TEXT_MODEL = "deepseek-chat"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
_VALID_PAGE_KINDS = {"cover", "toc", "mindmap", "prototype", "flow", "text", "table", "mixed"}
_VALID_ANOMALY_KINDS = {
    "not_developed",
    "suspect_bug",
    "missing_button",
    "broken_arrow",
    "ambiguous",
    "typo",
    "other",
}
_VALID_ORIGINS = {"inline", "annotation"}
_VALID_CONFIDENCES = {"high", "medium", "low"}

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

_PAGE_CARD_CONTRACT = """
## 输出格式（严格 JSON 对象，不要输出任何额外说明或 Markdown 围栏）
只返回一个符合以下结构的 JSON 对象，所有字段名必须完全匹配、不得新增额外字段：
{
  "page_no": 1,
  "page_kind": "cover|toc|mindmap|prototype|flow|text|table|mixed",
  "title": "页面标题（≤200字）",
  "section_path": ["一级章节", "二级章节"],
  "summary": "3-6句功能与规则摘要，已占位符化、无装饰描述",
  "hierarchy": [{"title": "节点名", "level": 1, "note": "", "children": []}],
  "controls": [{"control": "控件名", "action": "动作", "expected": "预期结果", "origin": "inline|annotation"}],
  "annotations": [{"annotation": "外部批注原文", "control": "绑定控件", "action": "动作", "expected": "预期结果"}],
  "rules": ["业务规则1"],
  "fields": ["字段名：类型/约束/说明"],
  "anomalies": [{"kind": "not_developed|suspect_bug|missing_button|broken_arrow|ambiguous|typo|other", "detail": "事实描述", "where": "位置"}],
  "confidence": "high|medium|low"
}
注意：没有内容的数组一律返回 []；不要调用任何工具，直接输出 JSON。
"""

_VISION_SYSTEM_PROMPT = (
    EXTRACTOR_PROMPT.replace("可用 `read_page_text` 读取一次；", "已直接附在下方文本中；")
    + "\n"
    + EXTRACTOR_GUARD.replace("不得调用除 read_page_text 之外的工具。", "不得调用任何工具。")
    + "\n"
    + _PAGE_CARD_CONTRACT
)

_TEXT_SYSTEM_PROMPT = (
    """你是 PRD 单页提取员。本页已确认是**纯文本 / 表格页**（不含原型图或流程图），下方提供的是无损提取并已擦除重复水印的完整页面文字。

请按清洗规矩提取结构化单页卡片（PageCard），全部使用简体中文：
1. 完整提取本页定义的功能规则（rules）、字段定义（fields）、控件/交互说明（controls）和章节层级（hierarchy / section_path）。
2. 所有示例数据占位符化（例如具体人名→`<昵称>`，具体金额→`<金额>`，具体手机号→`<手机号>`）。
3. 如实记录页面中的异常与待澄清点（如写着"暂未开发/敬请期待/开发中"却给出逻辑、规则自相矛盾、文案错别字、字段缺失说明），原样写入 anomalies，禁止脑补。
4. 只依据本页内容提取，不要推测其他页面或整份 PRD 的内容。
"""
    + _PAGE_CARD_CONTRACT
)


@dataclass
class PageExtractOutcome:
    page_no: int
    route: str  # "vision" | "text" | "cache"
    card: PageCard | None = None
    error: str | None = None
    elapsed_ms: int = 0


@dataclass
class ExtractionSummary:
    job_id: str
    total_pages: int
    succeeded: int
    failed_pages: list[int] = field(default_factory=list)
    vision_count: int = 0
    text_count: int = 0
    cached_count: int = 0
    elapsed_ms: int = 0
    outcomes: list[PageExtractOutcome] = field(default_factory=list)


def extract_concurrency() -> int:
    raw = os.getenv("PRD_EXTRACT_CONCURRENCY", str(DEFAULT_EXTRACT_CONCURRENCY)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_EXTRACT_CONCURRENCY
    return max(1, min(16, value))


def text_fast_path_enabled() -> bool:
    raw = os.getenv("PRD_TEXT_FAST_PATH", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _should_disable_thinking(model: str, base_url: str | None) -> bool:
    flag = os.getenv("PRD_VISION_DISABLE_THINKING", "auto").strip().lower()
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
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content or "")


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
        text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def _clip(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text[:limit].strip() if len(text) > limit else text


def _normalize_hierarchy(nodes: Any, depth: int = 1) -> list[dict[str, Any]]:
    if not isinstance(nodes, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        title = _clip(node.get("title"), 200)
        if not title:
            continue
        raw_level = node.get("level", depth)
        try:
            level = max(1, min(6, int(raw_level)))
        except (TypeError, ValueError):
            level = max(1, min(6, depth))
        cleaned.append(
            {
                "title": title,
                "level": level,
                "note": _clip(node.get("note"), 2000),
                "children": _normalize_hierarchy(node.get("children"), depth + 1),
            }
        )
    return cleaned


def _coerce_card_payload(raw: dict[str, Any], page_no: int) -> dict[str, Any]:
    """Normalize minor model deviations while keeping strict PageCard validation intact."""
    page_kind = str(raw.get("page_kind") or "mixed").strip().lower()
    if page_kind not in _VALID_PAGE_KINDS:
        page_kind = "mixed"

    title = _clip(raw.get("title"), 200) or f"第 {page_no} 页"
    summary = _clip(raw.get("summary"), 2000) or f"第 {page_no} 页需求说明。"

    section_path: list[str] = []
    raw_sections = raw.get("section_path")
    if isinstance(raw_sections, list):
        for item in raw_sections:
            clipped = _clip(item, 200)
            if clipped:
                section_path.append(clipped)
    elif isinstance(raw_sections, str) and raw_sections.strip():
        section_path = [_clip(p, 200) for p in re.split(r"[/|>]+", raw_sections) if p.strip()]

    controls: list[dict[str, Any]] = []
    for item in raw.get("controls") or []:
        if not isinstance(item, dict):
            continue
        control = _clip(item.get("control"), 200)
        action = _clip(item.get("action"), 2000)
        expected = _clip(item.get("expected"), 2000)
        if not (control and action and expected):
            continue
        origin = str(item.get("origin") or "inline").strip().lower()
        if origin not in _VALID_ORIGINS:
            origin = "inline"
        controls.append({"control": control, "action": action, "expected": expected, "origin": origin})

    annotations: list[dict[str, Any]] = []
    for item in raw.get("annotations") or []:
        if not isinstance(item, dict):
            continue
        annotation = _clip(item.get("annotation"), 2000)
        control = _clip(item.get("control"), 200)
        action = _clip(item.get("action"), 2000)
        expected = _clip(item.get("expected"), 2000)
        if not (annotation and control and action and expected):
            continue
        annotations.append(
            {"annotation": annotation, "control": control, "action": action, "expected": expected}
        )

    rules = [_clip(item, 2000) for item in (raw.get("rules") or []) if _clip(item, 2000)]
    fields = [_clip(item, 2000) for item in (raw.get("fields") or []) if _clip(item, 2000)]

    anomalies: list[dict[str, Any]] = []
    for item in raw.get("anomalies") or []:
        if not isinstance(item, dict):
            continue
        detail = _clip(item.get("detail"), 2000)
        if not detail:
            continue
        kind = str(item.get("kind") or "other").strip().lower()
        if kind not in _VALID_ANOMALY_KINDS:
            kind = "other"
        anomalies.append({"kind": kind, "detail": detail, "where": _clip(item.get("where"), 2000)})

    confidence = str(raw.get("confidence") or "medium").strip().lower()
    if confidence not in _VALID_CONFIDENCES:
        confidence = "medium"

    return {
        "page_no": page_no,
        "page_kind": page_kind,
        "title": title,
        "section_path": section_path,
        "summary": summary,
        "hierarchy": _normalize_hierarchy(raw.get("hierarchy")),
        "controls": controls,
        "annotations": annotations,
        "rules": rules,
        "fields": fields,
        "anomalies": anomalies,
        "confidence": confidence,
    }


def _parse_page_card(raw_text: str, page_no: int) -> PageCard:
    json_text = _extract_json_text(raw_text)
    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        raise ValueError("PageCard JSON 顶层必须是对象。")
    return PageCard.model_validate(_coerce_card_payload(payload, page_no))


class _AdaptiveJsonCaller:
    """Wraps a LangChain chat model with JSON mode, thinking toggle, and backoff."""

    def __init__(
        self,
        *,
        build_model: Callable[[bool], Any],
        use_thinking_disable: bool = False,
        use_json_mode: bool = True,
    ) -> None:
        self._build_model = build_model
        self._thinking_disable = use_thinking_disable
        self._json_mode = use_json_mode
        self._cached_model: Any | None = None

    def _get_model(self) -> Any:
        if self._cached_model is None:
            base = self._build_model(self._thinking_disable)
            self._cached_model = (
                base.bind(response_format={"type": "json_object"})
                if self._json_mode and hasattr(base, "bind")
                else base
            )
        return self._cached_model

    async def call(self, messages: list[Any]) -> str:
        delays = (1.5, 3.5, 7.0)
        for attempt in range(len(delays) + 1):
            try:
                response = await self._get_model().ainvoke(messages, config={"tags": ["nostream"]})
                return _content_to_text(getattr(response, "content", response))
            except BadRequestError as exc:
                msg = str(exc).lower()
                # Gracefully degrade provider-specific optional parameters once.
                if self._thinking_disable and ("enable_thinking" in msg or "extra" in msg or "unknown" in msg):
                    logger.info("Vision provider does not accept enable_thinking; retrying without it.")
                    self._thinking_disable = False
                    self._cached_model = None
                    continue
                if self._json_mode and ("response_format" in msg or "json_object" in msg):
                    logger.info("Provider does not accept response_format=json_object; retrying in plain mode.")
                    self._json_mode = False
                    self._cached_model = None
                    continue
                raise
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                if attempt >= len(delays):
                    raise
                sleep_for = delays[attempt] + random.uniform(0.0, 0.5)
                logger.warning(
                    "Transient LLM error (%s), retrying in %.1fs (attempt %d/%d)",
                    type(exc).__name__,
                    sleep_for,
                    attempt + 1,
                    len(delays),
                )
                await asyncio.sleep(sleep_for)
        raise RuntimeError("unreachable")


def _build_default_vision_caller() -> _AdaptiveJsonCaller:
    model = os.getenv("PRD_VISION_MODEL", "").strip()
    api_key = (
        os.getenv("PRD_VISION_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    if not model or not api_key:
        raise PrdCleanError(
            "vision_config",
            "未配置 PRD_VISION_MODEL 或 PRD_VISION_API_KEY，请在 .env 中补齐多模态视觉模型配置。",
            503,
        )
    base_url = (
        os.getenv("PRD_VISION_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or None
    )
    disable_thinking = _should_disable_thinking(model, base_url)

    def factory(disable: bool) -> ChatOpenAI:
        kwargs: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "timeout": 120,
            "max_retries": 0,
            "max_tokens": 4096,
            "api_key": api_key,
        }
        if base_url:
            kwargs["base_url"] = base_url
        if disable:
            kwargs["extra_body"] = {"enable_thinking": False}
        return ChatOpenAI(**kwargs)

    return _AdaptiveJsonCaller(build_model=factory, use_thinking_disable=disable_thinking, use_json_mode=True)


def _build_default_text_caller() -> _AdaptiveJsonCaller:
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        raise PrdCleanError("llm_config", "服务端未配置 DEEPSEEK_API_KEY。", 503)
    model = (
        os.getenv("PRD_FAST_TEXT_MODEL", "").strip()
        or os.getenv("PRD_AUDIT_MODEL", "").strip()
        or os.getenv("DEEPSEEK_MODEL", DEFAULT_TEXT_MODEL).strip()
        or DEFAULT_TEXT_MODEL
    )

    def factory(_: bool) -> ChatDeepSeek:
        return ChatDeepSeek(
            model=model,
            temperature=0,
            timeout=120,
            max_retries=0,
            max_tokens=4096,
        )

    return _AdaptiveJsonCaller(build_model=factory, use_thinking_disable=False, use_json_mode=True)


def _wrap_injected_model(model: Any) -> _AdaptiveJsonCaller:
    return _AdaptiveJsonCaller(build_model=lambda _: model, use_thinking_disable=False, use_json_mode=False)


def _read_page_text(path_str: str) -> str:
    if not path_str:
        return ""
    path = Path(path_str)
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if len(text) > MAX_PAGE_TEXT_CHARS:
        text = text[:MAX_PAGE_TEXT_CHARS] + "\n\n（本页文字过长，已截断）"
    return text


def _load_image_data_uri(path_str: str) -> tuple[str | None, str | None]:
    if not path_str:
        return None, "missing_path"
    path = Path(path_str)
    try:
        data = path.read_bytes()
    except OSError:
        return None, f"无法读取整页图：{path.name}"
    if len(data) > 500_000 and not data.startswith(b"\xff\xd8\xff"):
        data = compress_page_image(data)
    if len(data) > MAX_IMAGE_BYTES:
        return None, f"整页图过大（{len(data)} 字节）"
    mime = "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png"
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}", None


def _select_route(page: PageEntry, *, allow_text_fast_path: bool, has_text_caller: bool) -> str:
    if not page.image_path:
        return "text"
    if allow_text_fast_path and has_text_caller and not page.has_visual and page.chars >= 20:
        return "text"
    return "vision"


async def _extract_one_page(
    *,
    page: PageEntry,
    filename: str,
    route: str,
    vision_caller: _AdaptiveJsonCaller | None,
    text_caller: _AdaptiveJsonCaller | None,
) -> PageCard:
    page_text = _read_page_text(page.text_path)

    if route == "text":
        caller = text_caller or vision_caller
        if caller is None:
            raise PrdCleanError("llm_config", "未配置可用的提取模型。", 503)
        messages: list[Any] = [
            SystemMessage(content=_TEXT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"文档：《{filename}》\n"
                    f"页号：{page.page_no}\n"
                    f"请提取本页的 PageCard JSON：\n\n"
                    f"{page_text or '（本页无文本）'}"
                )
            ),
        ]
    else:
        if vision_caller is None:
            raise PrdCleanError("vision_config", "未配置多模态视觉模型，无法处理含图页面。", 503)
        caller = vision_caller
        data_uri, img_err = _load_image_data_uri(page.image_path)
        prompt_text = (
            f"文档：《{filename}》\n"
            f"页号：{page.page_no}\n"
            "请以整页图为准（图与文字冲突以图为准），直接返回本页的 PageCard JSON。\n\n"
            f"本页已去水印的辅助文字：\n{page_text or '（本页无提取文字，请完全依据整页图判断）'}"
        )
        if data_uri:
            human_content: Any = [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]
        else:
            human_content = (
                f"{prompt_text}\n\n[整页图加载异常：{img_err}；请如实记录到 anomalies(kind=other)，切勿脑补画面]"
            )
        messages = [SystemMessage(content=_VISION_SYSTEM_PROMPT), HumanMessage(content=human_content)]

    raw = await caller.call(messages)
    try:
        return _parse_page_card(raw, page.page_no)
    except (ValueError, ValidationError) as exc:
        # Lightweight text-only JSON repair round (no need to re-upload the image).
        repair_caller = text_caller or caller
        repair_messages = [
            SystemMessage(
                content=(
                    "你是 JSON 卡片格式修复员。请把下面不合法的 PageCard 输出修正为严格合法的 JSON 对象，"
                    "不要编造内容，只修复格式与缺失必填字段。"
                    + _PAGE_CARD_CONTRACT
                )
            ),
            HumanMessage(
                content=(
                    f"页号：{page.page_no}\n"
                    f"校验报错：{str(exc)[:600]}\n"
                    f"待修复输出：\n{raw[:8000]}"
                )
            ),
        ]
        repaired = await repair_caller.call(repair_messages)
        return _parse_page_card(repaired, page.page_no)


async def extract_pages(
    *,
    store: PrdStore,
    manifest: PageManifest,
    vision_model: Any | None = None,
    text_model: Any | None = None,
    concurrency: int | None = None,
    text_fast_path: bool | None = None,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> ExtractionSummary:
    """Concurrently extract ``PageCard`` for every kept page in ``manifest``."""
    started = time.monotonic()
    kept_pages = [page for page in manifest.pages if not page.dropped]
    total = len(kept_pages)
    if total == 0:
        return ExtractionSummary(job_id=manifest.job_id, total_pages=0, succeeded=0)

    allow_fast = text_fast_path_enabled() if text_fast_path is None else bool(text_fast_path)
    limit = max(1, concurrency or extract_concurrency())

    async def emit(event: dict[str, Any]) -> None:
        if progress is None:
            return
        res = progress(event)
        if isinstance(res, Awaitable):
            await res

    # Step 1: check disk cache so resume / retry skips already-extracted pages instantly.
    outcomes: dict[int, PageExtractOutcome] = {}
    pending: list[PageEntry] = []
    cached_count = 0
    for page in kept_pages:
        if not force:
            try:
                existing = store.read_card(manifest.job_id, page.page_no)
            except PrdCleanError:
                existing = None
            if existing is not None:
                cached_count += 1
                outcomes[page.page_no] = PageExtractOutcome(
                    page_no=page.page_no,
                    route="cache",
                    card=existing,
                    elapsed_ms=0,
                )
                continue
        pending.append(page)

    # Decide which callers are actually needed for pending pages.
    has_text_model = text_model is not None or bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    routes = {
        page.page_no: _select_route(page, allow_text_fast_path=allow_fast, has_text_caller=has_text_model)
        for page in pending
    }
    need_vision = any(route == "vision" for route in routes.values())
    need_text = any(route == "text" for route in routes.values())

    vision_caller: _AdaptiveJsonCaller | None = None
    if need_vision:
        vision_caller = (
            _wrap_injected_model(vision_model) if vision_model is not None else _build_default_vision_caller()
        )
    text_caller: _AdaptiveJsonCaller | None = None
    if need_text or has_text_model:
        if text_model is not None:
            text_caller = _wrap_injected_model(text_model)
        elif has_text_model:
            text_caller = _build_default_text_caller()

    completed = cached_count
    vision_done = 0
    text_done = 0
    failed_pages: list[int] = []

    await emit(
        {
            "event": "start",
            "total": total,
            "completed": completed,
            "cached_count": cached_count,
            "vision_planned": sum(1 for r in routes.values() if r == "vision"),
            "text_planned": sum(1 for r in routes.values() if r == "text"),
            "concurrency": limit,
            "pages": [
                {
                    "page_no": page.page_no,
                    "status": "done" if page.page_no in outcomes else "pending",
                    "route": (
                        "cache"
                        if page.page_no in outcomes
                        else routes.get(page.page_no, "vision")
                    ),
                    "page_kind": outcomes[page.page_no].card.page_kind if page.page_no in outcomes and outcomes[page.page_no].card else None,
                    "title": outcomes[page.page_no].card.title if page.page_no in outcomes and outcomes[page.page_no].card else None,
                    "anomaly_count": len(outcomes[page.page_no].card.anomalies) if page.page_no in outcomes and outcomes[page.page_no].card else 0,
                }
                for page in kept_pages
            ],
        }
    )

    semaphore = asyncio.Semaphore(limit)

    async def worker(page: PageEntry) -> None:
        nonlocal completed, vision_done, text_done
        route = routes[page.page_no]
        async with semaphore:
            await emit({"event": "page_start", "page_no": page.page_no, "route": route})
            t0 = time.monotonic()
            try:
                card = await _extract_one_page(
                    page=page,
                    filename=manifest.document.filename,
                    route=route,
                    vision_caller=vision_caller,
                    text_caller=text_caller,
                )
                store.save_card(manifest.job_id, card)
                elapsed = max(1, int((time.monotonic() - t0) * 1000))
                outcomes[page.page_no] = PageExtractOutcome(
                    page_no=page.page_no,
                    route=route,
                    card=card,
                    elapsed_ms=elapsed,
                )
                if route == "vision":
                    vision_done += 1
                else:
                    text_done += 1
                completed += 1
                await emit(
                    {
                        "event": "page_done",
                        "page_no": page.page_no,
                        "route": route,
                        "status": "done",
                        "completed": completed,
                        "total": total,
                        "vision_count": vision_done,
                        "text_count": text_done,
                        "cached_count": cached_count,
                        "failed_count": len(failed_pages),
                        "page_kind": card.page_kind,
                        "title": card.title,
                        "controls": len(card.controls),
                        "anomalies": len(card.anomalies),
                        "elapsed_ms": elapsed,
                    }
                )
            except Exception as exc:
                elapsed = max(1, int((time.monotonic() - t0) * 1000))
                err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                logger.warning("Page %d extraction failed (%s): %s", page.page_no, route, err_msg)
                failed_pages.append(page.page_no)
                completed += 1
                outcomes[page.page_no] = PageExtractOutcome(
                    page_no=page.page_no,
                    route=route,
                    card=None,
                    error=err_msg,
                    elapsed_ms=elapsed,
                )
                await emit(
                    {
                        "event": "page_error",
                        "page_no": page.page_no,
                        "route": route,
                        "status": "error",
                        "completed": completed,
                        "total": total,
                        "vision_count": vision_done,
                        "text_count": text_done,
                        "cached_count": cached_count,
                        "failed_count": len(failed_pages),
                        "error": err_msg,
                        "elapsed_ms": elapsed,
                    }
                )

    if pending:
        await asyncio.gather(*(worker(page) for page in pending))

    ordered_outcomes = [outcomes[page.page_no] for page in kept_pages if page.page_no in outcomes]
    failed_pages.sort()
    succeeded = sum(1 for item in ordered_outcomes if item.card is not None)
    elapsed_ms = max(1, int((time.monotonic() - started) * 1000))

    summary = ExtractionSummary(
        job_id=manifest.job_id,
        total_pages=total,
        succeeded=succeeded,
        failed_pages=failed_pages,
        vision_count=vision_done,
        text_count=text_done,
        cached_count=cached_count,
        elapsed_ms=elapsed_ms,
        outcomes=ordered_outcomes,
    )
    await emit(
        {
            "event": "done",
            "total": total,
            "completed": completed,
            "succeeded": succeeded,
            "vision_count": vision_done,
            "text_count": text_done,
            "cached_count": cached_count,
            "failed_count": len(failed_pages),
            "elapsed_ms": elapsed_ms,
        }
    )
    if succeeded == 0 and failed_pages:
        first_err = next((o.error for o in ordered_outcomes if o.error), "全部页面提取失败")
        raise PrdCleanError("extract_all_failed", f"所有保留页提取均失败：{first_err}", 502)
    return summary
