"""The PRD cleaning graph: 1 coordinator + 2 subagents, no shortcuts.

* coordinator  — ``prd_agent``: only calls ``parse_prd`` and dispatches ``task``.
* page_extractor (multimodal) — one page per call, schema locked by ``response_format``.
* prd_auditor (text) — cross-page review, writes the two final files.
"""

from __future__ import annotations

import logging
import os

from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.subagents import SubAgent
from dotenv import load_dotenv
from langchain.agents.structured_output import ToolStrategy
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

from prd_cleaner.middleware import (
    PageCardSinkMiddleware,
    PageImageMiddleware,
    PrdContextMiddleware,
)
from prd_cleaner.prompts import (
    AUDITOR_GUARD,
    AUDITOR_PROMPT,
    EXTRACTOR_GUARD,
    EXTRACTOR_PROMPT,
    MAIN_PROMPT,
)
from prd_cleaner.schemas import PageCard
from prd_cleaner.state import PrdCleanState
from prd_cleaner.tools import (
    list_page_cards,
    parse_prd,
    read_page_cards,
    read_page_text,
    read_prd_manifest,
    save_clean_prd,
    save_issues,
)


load_dotenv()
logger = logging.getLogger(__name__)
DEFAULT_AUDIT_MODEL = "deepseek-chat"
DEFAULT_VISION_MODEL = "gpt-4o"


def audit_model() -> ChatDeepSeek:
    return ChatDeepSeek(
        model=os.getenv("PRD_AUDIT_MODEL") or os.getenv("DEEPSEEK_MODEL", DEFAULT_AUDIT_MODEL),
        temperature=0,
        timeout=300,
        max_retries=2,
        max_tokens=8192,
    )


def vision_model() -> ChatOpenAI:
    """OpenAI-compatible multimodal model; only this subagent ever sees an image."""
    model = os.getenv("PRD_VISION_MODEL", "").strip()
    base_url = (
        os.getenv("PRD_VISION_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or None
    )
    api_key = (
        os.getenv("PRD_VISION_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
        or "not-configured"
    )
    if not model:
        logger.warning(
            "PRD_VISION_MODEL is not configured; page_extractor falls back to %s and will fail "
            "until PRD_VISION_MODEL / PRD_VISION_BASE_URL / PRD_VISION_API_KEY are set.",
            DEFAULT_VISION_MODEL,
        )
        model = DEFAULT_VISION_MODEL
    kwargs = {
        "model": model,
        "temperature": 0,
        "timeout": 300,
        "max_retries": 2,
        "max_tokens": 4096,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def build_subagents(model: ChatOpenAI) -> list[SubAgent]:
    page_extractor: SubAgent = {
        "name": "page_extractor",
        "description": (
            "单页看图提取员。一次只处理一个整页：读取该页整页高清图和页文字，"
            "按四条清洗规矩输出结构化单页卡片（PageCard）。主智能体每次只派一页。"
        ),
        "system_prompt": f"{EXTRACTOR_PROMPT}\n{EXTRACTOR_GUARD}",
        "model": model,
        "tools": [read_page_text],
        "middleware": [PageImageMiddleware()],
        "response_format": ToolStrategy(PageCard),
    }
    prd_auditor: SubAgent = {
        "name": "prd_auditor",
        "description": (
            "跨页质检员。读取全部单页卡片与目录，统一术语、归并条目、"
            "给 NOT_DEVELOPED / SUSPECT_BUG / ENTRY_ONLY 打标签，"
            "落盘 clean_prd.json 与 prd_issues.md。整份文档只调一次。"
        ),
        "system_prompt": f"{AUDITOR_PROMPT}\n{AUDITOR_GUARD}",
        "model": audit_model(),
        "tools": [
            read_prd_manifest,
            list_page_cards,
            read_page_cards,
            save_clean_prd,
            save_issues,
        ],
        "middleware": [],
    }
    return [page_extractor, prd_auditor]


def build_agent(model=None, vision=None):
    """Compile the graph. ``model`` / ``vision`` are injectable for tests."""
    model = model or audit_model()
    vision = vision or vision_model()
    return create_deep_agent(
        model=model,
        tools=[parse_prd],
        subagents=build_subagents(vision),
        middleware=[
            PrdContextMiddleware(),
            # No shell, no state-backed file writes: everything goes through tools.
            FilesystemMiddleware(tools=["read_file"]),
            PageCardSinkMiddleware(),
        ],
        system_prompt=MAIN_PROMPT,
        state_schema=PrdCleanState,
        name="prd_cleaner",
    )


prd_agent = build_agent()