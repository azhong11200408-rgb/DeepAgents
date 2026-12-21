"""Fast Stage-3 cross-page PRD auditor.

Replaces the multi-turn ``prd_auditor`` subagent (which spent 8–12 sequential
tool turns paging through cards and re-emitted all ``pages`` summaries inside an
escaped tool-call JSON string) with:

* Zero-roundtrip disk loading of manifest, catalog, and all PageCards.
* Deterministic assembly of ``CleanPRD.pages``, ``source`` and ``generated_at``
  (cutting ~30–50% of LLM output tokens).
* Parallel generation (``asyncio.gather``) of ``clean_prd.json`` and
  ``prd_issues.md``.
* Automatic concurrent Map-Reduce for large documents (>28 pages or >45k chars)
  so 80–150 page PRDs never truncate at 8192 output tokens.
"""

from __future__ import annotations

import asyncio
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
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.prompts import AUDITOR_GUARD
from prd_cleaner.schemas import (
    CleanPRD,
    CleanPRDSource,
    CleanPage,
    ControlSpec,
    GlossaryEntry,
    PageCard,
    PageManifest,
    RequirementItem,
    SectionNode,
    StrictModel,
)
from prd_cleaner.services.storage import PrdStore, utc_now


logger = logging.getLogger(__name__)

DEFAULT_AUDIT_MODEL = "deepseek-chat"
DEFAULT_AUDIT_CONCURRENCY = 4
DIRECT_MAX_CARDS = 28
DIRECT_MAX_CHARS = 45_000
BATCH_MAX_CARDS = 14
BATCH_MAX_CHARS = 20_000
MAX_CATALOG_CHARS = 6_000
_VALID_TAGS = {"NOT_DEVELOPED", "SUSPECT_BUG", "ENTRY_ONLY"}
_VALID_ORIGINS = {"inline", "annotation"}

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class _AuditCleanDraft(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    sections: list[SectionNode] = Field(min_length=1)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    items: list[RequirementItem] = Field(min_length=1)


class _BatchAuditDraft(StrictModel):
    sections: list[SectionNode] = Field(default_factory=list)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    items: list[RequirementItem] = Field(default_factory=list)
    local_issues: list[str] = Field(default_factory=list)


class _GlobalReduceDraft(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    sections: list[SectionNode] = Field(min_length=1)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    drop_entry_only_ids: list[str] = Field(default_factory=list)
    extra_tags: list[dict[str, Any]] = Field(default_factory=list)


@dataclass
class AuditResult:
    job_id: str
    clean_prd: CleanPRD
    clean_prd_path: Path
    issues_markdown: str
    issues_path: Path
    tag_counts: dict[str, int]
    missing_pages: list[int] = field(default_factory=list)
    mode: str = "direct"
    elapsed_ms: int = 0


_CLEAN_SYSTEM_PROMPT = f"""你是 PRD 跨页质检员（纯文本强推理，不改写事实，不编造功能）。

根据提供的全部单页卡片与目录，一次性完成跨页归纳并输出严格合法的 JSON 对象（不需要输出 pages/source/generated_at，系统会自动拼装）：
1. **统一术语（glossary）**：同一概念的不同叫法收敛为一个标准词（canonical + aliases + note）。
2. **章节树（sections）**：结合目录和单页 section_path，归纳出清晰的层级章节树与对应页码。
3. **归并需求条目（items）**：同一功能跨页出现时合并为一条 RequirementItem，page_nos 写全，保留控件交互（controls）与业务规则（rules）。
4. **三类高危标签逐条核对**（命中必须填写 tag_reason）：
   - `NOT_DEVELOPED`：界面写着"暂未开发/敬请期待/开发中"，却仍给出功能注释或交互说明。
   - `SUSPECT_BUG`：交互违背常识或明显复制粘贴写错（如"点帖子正文跳个人主页"、"取消按钮提交表单"）。
   - `ENTRY_ONLY`：只有跳转入口、全文没有对应详情页或展开内容的二级页。
5. **保留占位符**：`<昵称>`、`<金额>` 等占位符原样保留；若卡片中残留明显示例数据，改成占位符。

## 输出 JSON 结构（只返回 JSON 对象，不要 Markdown 围栏）
{{
  "title": "PRD 规范标题",
  "sections": [{{"title": "一级章节", "level": 1, "page_nos": [1, 2], "children": []}}],
  "glossary": [{{"canonical": "规范术语", "aliases": ["别名"], "note": "简短说明"}}],
  "items": [
    {{
      "id": "R-001",
      "page_nos": [1],
      "section": "所属章节",
      "title": "功能条目名",
      "description": "清晰精炼的功能说明（已占位符化）",
      "controls": [{{"control": "控件", "action": "动作", "expected": "预期", "origin": "inline|annotation"}}],
      "rules": ["业务规则"],
      "tags": ["NOT_DEVELOPED|SUSPECT_BUG|ENTRY_ONLY"],
      "tag_reason": "打标理由（无标签时留空字符串）"
    }}
  ]
}}

{AUDITOR_GUARD}
"""

_BATCH_SYSTEM_PROMPT = f"""你是 PRD 分片跨页质检员（纯文本强推理，不改写事实，不编造功能）。

下面给你的是整份 PRD 的其中一段连续页面卡片。请对本段页面完成局部术语提取、局部章节树、局部需求条目归并、三类高危标签（NOT_DEVELOPED / SUSPECT_BUG / ENTRY_ONLY）初筛，以及本段发现的疑点列表。

## 输出 JSON 结构（只返回 JSON 对象，不要 Markdown 围栏）
{{
  "sections": [{{"title": "章节名", "level": 1, "page_nos": [1, 2], "children": []}}],
  "glossary": [{{"canonical": "规范术语", "aliases": ["别名"], "note": "说明"}}],
  "items": [
    {{
      "id": "R-001",
      "page_nos": [1],
      "section": "所属章节",
      "title": "功能条目名",
      "description": "功能说明（已占位符化）",
      "controls": [{{"control": "控件", "action": "动作", "expected": "预期", "origin": "inline|annotation"}}],
      "rules": ["规则"],
      "tags": [],
      "tag_reason": ""
    }}
  ],
  "local_issues": ["- [p3] 具体疑点事实说明"]
}}

{AUDITOR_GUARD}
"""

_REDUCE_SYSTEM_PROMPT = f"""你是 PRD 全局跨页质检汇总员。

整份大文档已经分片归并为局部章节、局部术语和全部需求条目摘要。请你基于全局视角完成：
1. 给出文档规范总标题 `title`；
2. 合并去重并整理全文档的层级 `sections`；
3. 合并去重并收敛全文档的统一术语表 `glossary`；
4. 跨分片复核 `ENTRY_ONLY` 标签：如果某条目在一个分片被标为 `ENTRY_ONLY`，但在全局其他分片里其实有对应详情页，把它的 id 列入 `drop_entry_only_ids`；
5. 若发现跨分片的新增高危问题，可在 `extra_tags` 补充（`[{{"id": "R-012", "tag": "SUSPECT_BUG", "reason": "..."}}]`）。

只返回严格 JSON 对象：
{{
  "title": "PRD 规范标题",
  "sections": [{{"title": "一级章节", "level": 1, "page_nos": [1, 2], "children": []}}],
  "glossary": [{{"canonical": "规范术语", "aliases": ["别名"], "note": "说明"}}],
  "drop_entry_only_ids": [],
  "extra_tags": []
}}

{AUDITOR_GUARD}
"""

_ISSUES_SYSTEM_PROMPT = f"""你是 PRD 跨页质检员，负责输出一份**可直接发给产品经理快速确认的疑点清单（Markdown）**。

请严格依据提供的单页卡片异常汇总、页面摘要与缺页信息，按下面分组输出简洁、精准、带页码（如 `[p5]`）的清单（没有问题的分组写“无”或省略）：
## 1. 高危冲突与疑似错写（SUSPECT_BUG / 跨页矛盾）
## 2. 暂未开发但含交互说明（NOT_DEVELOPED）
## 3. 仅有入口缺详情页（ENTRY_ONLY）
## 4. 原型漏标与箭头歧义（missing_button / broken_arrow / ambiguous）
## 5. 缺失的通用规则（登录态 / 空态 / 异常态 / 权限 / 边界值）
## 6. 术语不一致与文案笔误
## 7. 解析缺页与覆盖范围说明（仅在存在缺失页时列出）

要求：
- 只陈述卡片和异常中的事实，不编造需求，不展开长篇大论。
- 每条写清页码 + 位置/模块 + 现象 + 需产品确认的具体问题。
- 保留 `<昵称>` 等占位符，不还原假数据。

{AUDITOR_GUARD}
"""


def _audit_model_name() -> str:
    return (
        os.getenv("PRD_AUDIT_MODEL", "").strip()
        or os.getenv("DEEPSEEK_MODEL", DEFAULT_AUDIT_MODEL).strip()
        or DEFAULT_AUDIT_MODEL
    )


def _audit_concurrency() -> int:
    raw = os.getenv("PRD_AUDIT_CONCURRENCY", str(DEFAULT_AUDIT_CONCURRENCY)).strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_AUDIT_CONCURRENCY
    return max(1, min(8, value))


def _default_audit_llm() -> ChatDeepSeek:
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        raise PrdCleanError("llm_config", "服务端未配置 DEEPSEEK_API_KEY。", 503)
    return ChatDeepSeek(
        model=_audit_model_name(),
        temperature=0,
        timeout=240,
        max_retries=0,
        max_tokens=8192,
    )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text") or "") if isinstance(block, dict) else str(block)
            for block in content
        )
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


def _compact_card(card: PageCard) -> dict[str, Any]:
    """Serialize a PageCard without empty arrays or redundant default fields."""
    data: dict[str, Any] = {
        "page_no": card.page_no,
        "kind": card.page_kind,
        "title": card.title,
        "summary": card.summary,
    }
    if card.section_path:
        data["section_path"] = card.section_path
    if card.hierarchy:
        data["hierarchy"] = [node.model_dump(mode="json", exclude_defaults=True) for node in card.hierarchy]
    if card.controls:
        data["controls"] = [c.model_dump(mode="json", exclude_defaults=True) for c in card.controls]
    if card.annotations:
        data["annotations"] = [a.model_dump(mode="json") for a in card.annotations]
    if card.rules:
        data["rules"] = card.rules
    if card.fields:
        data["fields"] = card.fields
    if card.anomalies:
        data["anomalies"] = [a.model_dump(mode="json", exclude_defaults=True) for a in card.anomalies]
    return data


def _coerce_sections(raw_sections: Any, fallback_pages: list[int], depth: int = 1) -> list[dict[str, Any]]:
    if not isinstance(raw_sections, list):
        return []
    result: list[dict[str, Any]] = []
    for node in raw_sections:
        if not isinstance(node, dict):
            continue
        title = _clip(node.get("title"), 200)
        if not title:
            continue
        try:
            level = max(1, min(6, int(node.get("level", depth))))
        except (TypeError, ValueError):
            level = max(1, min(6, depth))
        page_nos: list[int] = []
        for p in node.get("page_nos") or []:
            try:
                val = int(p)
                if val >= 1 and val not in page_nos:
                    page_nos.append(val)
            except (TypeError, ValueError):
                continue
        result.append(
            {
                "title": title,
                "level": level,
                "page_nos": page_nos,
                "children": _coerce_sections(node.get("children"), fallback_pages, depth + 1),
            }
        )
    return result


def _coerce_glossary(raw_glossary: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_glossary, list):
        return []
    entries: list[dict[str, Any]] = []
    for item in raw_glossary:
        if not isinstance(item, dict):
            continue
        canonical = _clip(item.get("canonical"), 200)
        if not canonical:
            continue
        aliases = [_clip(a, 200) for a in (item.get("aliases") or []) if _clip(a, 200)]
        entries.append(
            {"canonical": canonical, "aliases": aliases, "note": _clip(item.get("note"), 2000)}
        )
    return entries


def _coerce_items(raw_items: Any, default_page_no: int) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        return []
    items: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, 1):
        if not isinstance(item, dict):
            continue
        title = _clip(item.get("title"), 200)
        description = _clip(item.get("description"), 2000) or title
        if not title:
            continue
        page_nos: list[int] = []
        for p in item.get("page_nos") or []:
            try:
                val = int(p)
                if val >= 1 and val not in page_nos:
                    page_nos.append(val)
            except (TypeError, ValueError):
                continue
        if not page_nos:
            page_nos = [default_page_no]
        controls: list[dict[str, Any]] = []
        for ctrl in item.get("controls") or []:
            if not isinstance(ctrl, dict):
                continue
            c_name = _clip(ctrl.get("control"), 200)
            c_act = _clip(ctrl.get("action"), 2000)
            c_exp = _clip(ctrl.get("expected"), 2000)
            if not (c_name and c_act and c_exp):
                continue
            origin = str(ctrl.get("origin") or "inline").strip().lower()
            if origin not in _VALID_ORIGINS:
                origin = "inline"
            controls.append({"control": c_name, "action": c_act, "expected": c_exp, "origin": origin})
        rules = [_clip(r, 2000) for r in (item.get("rules") or []) if _clip(r, 2000)]
        tags = [
            str(t).strip().upper()
            for t in (item.get("tags") or [])
            if str(t).strip().upper() in _VALID_TAGS
        ]
        # Preserve unique tag order.
        tags = list(dict.fromkeys(tags))
        tag_reason = _clip(item.get("tag_reason"), 2000)
        items.append(
            {
                "id": _clip(item.get("id"), 200) or f"R-{idx:03d}",
                "page_nos": page_nos,
                "section": _clip(item.get("section"), 200) or "未归类",
                "title": title,
                "description": description,
                "controls": controls,
                "rules": rules,
                "tags": tags,
                "tag_reason": tag_reason,
            }
        )
    return items


def _fallback_items_from_cards(cards: list[PageCard]) -> list[dict[str, Any]]:
    return [
        {
            "id": f"R-{idx:03d}",
            "page_nos": [card.page_no],
            "section": " / ".join(card.section_path) or card.title,
            "title": card.title,
            "description": card.summary,
            "controls": [c.model_dump(mode="json") for c in card.controls],
            "rules": list(card.rules),
            "tags": [],
            "tag_reason": "",
        }
        for idx, card in enumerate(cards, 1)
    ]


def _fallback_sections_from_cards(cards: list[PageCard]) -> list[dict[str, Any]]:
    return [
        {
            "title": card.title,
            "level": 1,
            "page_nos": [card.page_no],
            "children": [],
        }
        for card in cards[:40]
    ]


async def _invoke_with_retry(llm: Any, messages: list[Any], *, json_mode: bool) -> str:
    runner = llm.bind(response_format={"type": "json_object"}) if json_mode and hasattr(llm, "bind") else llm
    delays = (1.5, 3.5, 7.0)
    for attempt in range(len(delays) + 1):
        try:
            response = await runner.ainvoke(messages, config={"tags": ["nostream"]})
            return _content_to_text(getattr(response, "content", response))
        except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
            if attempt >= len(delays):
                raise
            sleep_for = delays[attempt] + random.uniform(0.0, 0.5)
            logger.warning("Audit LLM transient error (%s), retrying in %.1fs", type(exc).__name__, sleep_for)
            await asyncio.sleep(sleep_for)
    raise RuntimeError("unreachable")


async def _ask_json(
    llm: Any,
    schema: type[BaseModel],
    system_prompt: str,
    user_payload: str,
    coercer: Callable[[dict[str, Any]], dict[str, Any]],
) -> BaseModel:
    messages: list[Any] = [SystemMessage(content=system_prompt), HumanMessage(content=user_payload)]
    raw = await _invoke_with_retry(llm, messages, json_mode=True)
    try:
        parsed = json.loads(_extract_json_text(raw))
        if not isinstance(parsed, dict):
            raise ValueError("顶层必须是 JSON 对象。")
        return schema.model_validate(coercer(parsed))
    except (ValueError, ValidationError) as exc:
        logger.warning("Audit JSON validation failed on first try (%s), attempting repair.", str(exc)[:160])
        repair_messages: list[Any] = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=(
                    f"你上一次返回的 JSON 未通过校验：\n{str(exc)[:800]}\n\n"
                    f"原始输出片段：\n{raw[:12000]}\n\n"
                    "请修正格式与字段错误，仅返回严格合法的 JSON 对象。"
                )
            ),
        ]
        repaired = await _invoke_with_retry(llm, repair_messages, json_mode=True)
        parsed = json.loads(_extract_json_text(repaired))
        if not isinstance(parsed, dict):
            raise ValueError("修复后仍不是 JSON 对象。")
        return schema.model_validate(coercer(parsed))


def _pre_aggregate_anomalies(
    cards: list[PageCard],
    manifest: PageManifest,
    missing_pages: list[int],
) -> dict[str, Any]:
    anomalies: list[dict[str, Any]] = []
    for card in cards:
        for anomaly in card.anomalies:
            anomalies.append(
                {
                    "page_no": card.page_no,
                    "title": card.title,
                    "kind": anomaly.kind,
                    "detail": anomaly.detail,
                    "where": anomaly.where,
                }
            )
    return {
        "filename": manifest.document.filename,
        "page_count": manifest.page_count,
        "kept_count": manifest.kept_count,
        "dropped_pages": [
            {"page_no": p.page_no, "reason": p.drop_reason}
            for p in manifest.pages
            if p.dropped
        ],
        "missing_pages": missing_pages,
        "anomalies": anomalies,
    }


def _read_catalog(manifest: PageManifest) -> str:
    if not manifest.catalog_path:
        return ""
    path = Path(manifest.catalog_path)
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text[:MAX_CATALOG_CHARS]


def _split_card_batches(cards: list[PageCard]) -> list[list[PageCard]]:
    batches: list[list[PageCard]] = []
    current: list[PageCard] = []
    current_chars = 0
    for card in cards:
        size = len(json.dumps(_compact_card(card), ensure_ascii=False))
        if current and (len(current) >= BATCH_MAX_CARDS or current_chars + size > BATCH_MAX_CHARS):
            batches.append(current)
            current = [card]
            current_chars = size
        else:
            current.append(card)
            current_chars += size
    if current:
        batches.append(current)
    return batches


async def _run_direct_audit(
    *,
    llm: Any,
    manifest: PageManifest,
    cards: list[PageCard],
    catalog_text: str,
    missing_pages: list[int],
    focus: str,
) -> tuple[_AuditCleanDraft, str]:
    compact_cards = [_compact_card(card) for card in cards]
    fallback_title = Path(manifest.document.filename).stem or "需求文档"
    default_page_no = cards[0].page_no
    all_page_nos = [card.page_no for card in cards]

    clean_payload = {
        "filename": manifest.document.filename,
        "focus": focus,
        "page_count": manifest.page_count,
        "kept_count": manifest.kept_count,
        "missing_pages": missing_pages,
        "catalog": catalog_text,
        "cards": compact_cards,
    }
    issues_payload = {
        "focus": focus,
        "pre_aggregated": _pre_aggregate_anomalies(cards, manifest, missing_pages),
        "pages_overview": [
            {
                "page_no": card.page_no,
                "kind": card.page_kind,
                "title": card.title,
                "section_path": card.section_path,
                "summary": card.summary,
                "controls": [c.model_dump(mode="json", exclude_defaults=True) for c in card.controls],
                "rules": card.rules,
            }
            for card in cards
        ],
    }

    def coerce_clean(raw: dict[str, Any]) -> dict[str, Any]:
        sections = _coerce_sections(raw.get("sections"), all_page_nos) or _fallback_sections_from_cards(cards)
        items = _coerce_items(raw.get("items"), default_page_no) or _fallback_items_from_cards(cards)
        return {
            "title": _clip(raw.get("title"), 200) or fallback_title,
            "sections": sections,
            "glossary": _coerce_glossary(raw.get("glossary")),
            "items": items,
        }

    async def build_clean() -> _AuditCleanDraft:
        return await _ask_json(
            llm,
            _AuditCleanDraft,
            _CLEAN_SYSTEM_PROMPT,
            json.dumps(clean_payload, ensure_ascii=False),
            coerce_clean,
        )

    async def build_issues() -> str:
        messages = [
            SystemMessage(content=_ISSUES_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(issues_payload, ensure_ascii=False)),
        ]
        md = (await _invoke_with_retry(llm, messages, json_mode=False)).strip()
        return md or "## 待澄清疑点\n\n未发现明显跨页疑点。"

    clean_draft, issues_md = await asyncio.gather(build_clean(), build_issues())
    return clean_draft, issues_md


async def _run_map_reduce_audit(
    *,
    llm: Any,
    manifest: PageManifest,
    cards: list[PageCard],
    catalog_text: str,
    missing_pages: list[int],
    focus: str,
    concurrency: int,
    emit: Callable[[dict[str, Any]], Awaitable[None]],
) -> tuple[_AuditCleanDraft, str]:
    batches = _split_card_batches(cards)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    batch_results: list[_BatchAuditDraft | None] = [None] * len(batches)
    done_batches = 0

    await emit({"event": "audit_batches_start", "total_batches": len(batches)})

    async def run_batch(index: int, batch_cards: list[PageCard]) -> None:
        nonlocal done_batches
        default_page_no = batch_cards[0].page_no
        page_nos = [c.page_no for c in batch_cards]
        payload = {
            "filename": manifest.document.filename,
            "batch": f"{index + 1}/{len(batches)}",
            "page_range": [page_nos[0], page_nos[-1]],
            "focus": focus,
            "catalog": catalog_text if index == 0 else "",
            "cards": [_compact_card(c) for c in batch_cards],
        }

        def coerce_batch(raw: dict[str, Any]) -> dict[str, Any]:
            local_issues = [
                _clip(x, 2000) for x in (raw.get("local_issues") or []) if _clip(x, 2000)
            ]
            return {
                "sections": _coerce_sections(raw.get("sections"), page_nos),
                "glossary": _coerce_glossary(raw.get("glossary")),
                "items": _coerce_items(raw.get("items"), default_page_no),
                "local_issues": local_issues,
            }

        async with semaphore:
            draft = await _ask_json(
                llm,
                _BatchAuditDraft,
                _BATCH_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False),
                coerce_batch,
            )
        batch_results[index] = draft
        done_batches += 1
        await emit(
            {
                "event": "audit_batch_done",
                "completed_batches": done_batches,
                "total_batches": len(batches),
                "batch": index + 1,
            }
        )

    await asyncio.gather(*(run_batch(i, b) for i, b in enumerate(batches)))

    # Merge items sequentially with continuous R-001..R-NNN ids.
    merged_items: list[RequirementItem] = []
    merged_sections_raw: list[dict[str, Any]] = []
    merged_glossary_raw: list[dict[str, Any]] = []
    all_local_issues: list[str] = []

    for draft in batch_results:
        if draft is None:
            continue
        for item in draft.items:
            merged_items.append(
                item.model_copy(update={"id": f"R-{len(merged_items) + 1:03d}"})
            )
        merged_sections_raw.extend(s.model_dump(mode="json") for s in draft.sections)
        merged_glossary_raw.extend(g.model_dump(mode="json") for g in draft.glossary)
        all_local_issues.extend(draft.local_issues)

    if not merged_items:
        merged_items = [
            RequirementItem.model_validate(item) for item in _fallback_items_from_cards(cards)
        ]

    # Parallel global reduce: (1) unify title/sections/glossary/cross-batch tags, (2) synthesize issues.md.
    fallback_title = Path(manifest.document.filename).stem or "需求文档"
    all_page_nos = [c.page_no for c in cards]

    reduce_payload = {
        "filename": manifest.document.filename,
        "page_count": manifest.page_count,
        "catalog": catalog_text,
        "local_sections": merged_sections_raw,
        "local_glossary": merged_glossary_raw,
        "items_index": [
            {
                "id": item.id,
                "page_nos": item.page_nos,
                "section": item.section,
                "title": item.title,
                "tags": item.tags,
                "tag_reason": item.tag_reason,
            }
            for item in merged_items
        ],
    }

    issues_payload = {
        "focus": focus,
        "pre_aggregated": _pre_aggregate_anomalies(cards, manifest, missing_pages),
        "batch_local_issues": all_local_issues,
        "tagged_items": [
            {
                "id": item.id,
                "page_nos": item.page_nos,
                "title": item.title,
                "tags": item.tags,
                "tag_reason": item.tag_reason,
            }
            for item in merged_items
            if item.tags
        ],
    }

    def coerce_reduce(raw: dict[str, Any]) -> dict[str, Any]:
        sections = _coerce_sections(raw.get("sections"), all_page_nos) or _fallback_sections_from_cards(cards)
        drop_ids = [str(x).strip() for x in (raw.get("drop_entry_only_ids") or []) if str(x).strip()]
        extra = [x for x in (raw.get("extra_tags") or []) if isinstance(x, dict)]
        return {
            "title": _clip(raw.get("title"), 200) or fallback_title,
            "sections": sections,
            "glossary": _coerce_glossary(raw.get("glossary")),
            "drop_entry_only_ids": drop_ids,
            "extra_tags": extra,
        }

    async def build_reduce() -> _GlobalReduceDraft:
        return await _ask_json(
            llm,
            _GlobalReduceDraft,
            _REDUCE_SYSTEM_PROMPT,
            json.dumps(reduce_payload, ensure_ascii=False),
            coerce_reduce,
        )

    async def build_issues() -> str:
        messages = [
            SystemMessage(content=_ISSUES_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(issues_payload, ensure_ascii=False)),
        ]
        md = (await _invoke_with_retry(llm, messages, json_mode=False)).strip()
        return md or "## 待澄清疑点\n\n未发现明显跨页疑点。"

    reduce_draft, issues_md = await asyncio.gather(build_reduce(), build_issues())

    # Apply global cross-batch tag adjustments.
    drop_set = set(reduce_draft.drop_entry_only_ids)
    extra_by_id: dict[str, tuple[str, str]] = {}
    for entry in reduce_draft.extra_tags:
        item_id = str(entry.get("id") or "").strip()
        tag = str(entry.get("tag") or "").strip().upper()
        reason = _clip(entry.get("reason"), 2000)
        if item_id and tag in _VALID_TAGS:
            extra_by_id[item_id] = (tag, reason)

    final_items: list[RequirementItem] = []
    for item in merged_items:
        tags = list(item.tags)
        reason = item.tag_reason
        if item.id in drop_set and "ENTRY_ONLY" in tags:
            tags = [t for t in tags if t != "ENTRY_ONLY"]
            if not tags:
                reason = ""
        if item.id in extra_by_id:
            tag, extra_reason = extra_by_id[item.id]
            if tag not in tags:
                tags.append(tag)
            if extra_reason:
                reason = f"{reason}；{extra_reason}".strip("；") if reason else extra_reason
        final_items.append(item.model_copy(update={"tags": tags, "tag_reason": reason}))

    clean_draft = _AuditCleanDraft(
        title=reduce_draft.title,
        sections=reduce_draft.sections,
        glossary=reduce_draft.glossary,
        items=final_items,
    )
    return clean_draft, issues_md


async def audit_job(
    *,
    store: PrdStore,
    manifest: PageManifest,
    failed_pages: list[int] | None = None,
    focus: str = "",
    model: Any | None = None,
    concurrency: int | None = None,
    progress: ProgressCallback | None = None,
) -> AuditResult:
    """Run Stage-3 cross-page audit and persist ``clean_prd.json`` + ``prd_issues.md``."""
    started = time.monotonic()

    async def emit(event: dict[str, Any]) -> None:
        if progress is None:
            return
        res = progress(event)
        if isinstance(res, Awaitable):
            await res

    cards: list[PageCard] = []
    missing_pages: list[int] = list(failed_pages or [])
    for page in manifest.pages:
        if page.dropped:
            continue
        try:
            card = store.read_card(manifest.job_id, page.page_no)
        except PrdCleanError:
            card = None
        if card is None:
            if page.page_no not in missing_pages:
                missing_pages.append(page.page_no)
            continue
        cards.append(card)
    missing_pages.sort()

    if not cards:
        raise PrdCleanError("no_cards", "没有可用于跨页质检的单页卡片。", 422)

    catalog_text = _read_catalog(manifest)
    compact_size = sum(len(json.dumps(_compact_card(card), ensure_ascii=False)) for card in cards)
    use_map_reduce = len(cards) > DIRECT_MAX_CARDS or compact_size > DIRECT_MAX_CHARS
    mode = "map_reduce" if use_map_reduce else "direct"

    await emit(
        {
            "event": "audit_start",
            "mode": mode,
            "card_count": len(cards),
            "compact_chars": compact_size,
            "missing_pages": missing_pages,
        }
    )

    llm = model if model is not None else _default_audit_llm()
    if use_map_reduce:
        draft, issues_md = await _run_map_reduce_audit(
            llm=llm,
            manifest=manifest,
            cards=cards,
            catalog_text=catalog_text,
            missing_pages=missing_pages,
            focus=focus.strip(),
            concurrency=concurrency or _audit_concurrency(),
            emit=emit,
        )
    else:
        draft, issues_md = await _run_direct_audit(
            llm=llm,
            manifest=manifest,
            cards=cards,
            catalog_text=catalog_text,
            missing_pages=missing_pages,
            focus=focus.strip(),
        )

    # Deterministically assemble pages/source/generated_at (saves 30–50% output tokens).
    clean_pages = [
        CleanPage(
            page_no=card.page_no,
            kind=card.page_kind,
            title=card.title,
            summary=card.summary,
        )
        for card in cards
    ]
    clean = CleanPRD(
        title=draft.title,
        source=CleanPRDSource(
            job_id=manifest.job_id,
            filename=manifest.document.filename,
            page_count=manifest.page_count,
            kept_count=manifest.kept_count,
            audit_model=_audit_model_name(),
        ),
        generated_at=utc_now(),
        sections=draft.sections,
        glossary=draft.glossary,
        items=draft.items,
        pages=clean_pages,
    )

    clean_path = store.save_clean_prd(manifest.job_id, clean)
    issues_path = store.save_issues(manifest.job_id, issues_md)

    tag_counts = {tag: 0 for tag in ("NOT_DEVELOPED", "SUSPECT_BUG", "ENTRY_ONLY")}
    for item in clean.items:
        for tag in item.tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    elapsed_ms = max(1, int((time.monotonic() - started) * 1000))
    await emit(
        {
            "event": "audit_done",
            "mode": mode,
            "item_count": len(clean.items),
            "section_count": len(clean.sections),
            "glossary_count": len(clean.glossary),
            "tag_counts": tag_counts,
            "elapsed_ms": elapsed_ms,
        }
    )

    return AuditResult(
        job_id=manifest.job_id,
        clean_prd=clean,
        clean_prd_path=clean_path,
        issues_markdown=issues_md,
        issues_path=issues_path,
        tag_counts=tag_counts,
        missing_pages=missing_pages,
        mode=mode,
        elapsed_ms=elapsed_ms,
    )
