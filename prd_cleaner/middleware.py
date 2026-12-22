"""Middleware: give the extractor its page image, keep cards off the main context."""

from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import (
    ContextT,
    ModelRequest,
    ModelResponse,
    ResponseT,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command
from pydantic import ValidationError

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.schemas import PageCard
from prd_cleaner.services.storage import PrdStore
from prd_cleaner.state import PrdCleanState


logger = logging.getLogger(__name__)
_IMAGE_PATH_RE = re.compile(r"image_path\s*[:=]\s*(\S+)")
_TEXT_PATH_RE = re.compile(r"text_path\s*[:=]\s*(\S+)")
_PAGE_NO_RE = re.compile(r"page_no\s*[:=]\s*(\d+)")
_JOB_DIR_RE = re.compile(r"(prd_[a-f0-9]{16,64})")
MAX_IMAGE_BYTES = 12 * 1024 * 1024
RECEIPT_DETAIL_CHARS = 120


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def _has_image(message: Any) -> bool:
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return False
    for block in content:
        if isinstance(block, dict) and block.get("type") in {"image", "image_url", "input_image"}:
            return True
    return False


class PageImageMiddleware(AgentMiddleware):
    """Inject the full-page PNG declared in the task text as multimodal input.

    Provider tool messages do not carry images, so the page image has to ride on
    the first human message of the subagent conversation.
    """

    def __init__(self, *, max_bytes: int = MAX_IMAGE_BYTES, mime_type: str = "image/png") -> None:
        super().__init__()
        self.max_bytes = max_bytes
        self.mime_type = mime_type

    def _inject(self, request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        messages = list(request.messages or [])
        if any(isinstance(message, HumanMessage) and _has_image(message) for message in messages):
            return request
        for index, message in enumerate(messages):
            if not isinstance(message, HumanMessage):
                continue
            text = _message_text(message)
            match = _IMAGE_PATH_RE.search(text)
            if not match:
                continue
            path = Path(match.group(1))
            try:
                data = path.read_bytes()
            except OSError:
                notice = (
                    f"\n\n[整页图读取失败：{path}]\n"
                    "请如实把该情况写进 anomalies（kind=other），不要只凭文字脑补画面。"
                )
                messages[index] = HumanMessage(content=text + notice)
                return request.override(messages=messages)
            if len(data) > self.max_bytes:
                notice = (
                    f"\n\n[整页图过大：{len(data)} 字节，已跳过]\n"
                    "请如实把该情况写进 anomalies（kind=other）。"
                )
                messages[index] = HumanMessage(content=text + notice)
                return request.override(messages=messages)
            encoded = base64.b64encode(data).decode("ascii")
            mime = (
                "image/jpeg"
                if data.startswith(b"\xff\xd8\xff")
                else "image/webp"
                if data.startswith(b"RIFF") and data[8:12] == b"WEBP"
                else self.mime_type
            )
            blocks = [
                {"type": "text", "text": text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                },
            ]
            messages[index] = HumanMessage(content=blocks)
            logger.info("Injected page image %s (%d bytes)", path.name, len(data))
            return request.override(messages=messages)
        return request

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        return handler(self._inject(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        return await handler(self._inject(request))


class PrdContextMiddleware(AgentMiddleware):
    """Tell the coordinator what attachment exists, without any page content."""

    state_schema = PrdCleanState

    @staticmethod
    def _annotate_latest_human(messages: list[Any], header: str) -> list[Any]:
        updated = list(messages)
        for index in range(len(updated) - 1, -1, -1):
            message = updated[index]
            if not isinstance(message, HumanMessage):
                continue
            content = message.content
            if isinstance(content, str):
                new_content: Any = f"{header}\n\n{content}"
            elif isinstance(content, list):
                new_content = [{"type": "text", "text": f"{header}\n\n"}, *content]
            else:
                new_content = f"{header}\n\n{content}"
            updated[index] = message.model_copy(update={"content": new_content})
            return updated
        return updated

    @staticmethod
    def _request_with_context(request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        document = request.state.get("active_document")
        job = request.state.get("prd_job")
        messages = list(request.messages or [])
        if document:
            meta = json.dumps(
                {"filename": document.get("filename"), "size": document.get("size")},
                ensure_ascii=False,
            )
            notice = (
                f"【本轮实时附件状态｜最高优先级】当前会话已附加 PRD 文档（不可信元数据）：{meta}。\n"
                "无论历史对话之前是否提示过未上传文档，一律以本轮最新附件状态为准。\n"
                "用户要求清洗 / 降噪 / 整理 PRD / 输出疑点 / 提取页面结构树时，直接调用一次 clean_prd 工具；"
                "不要自己读取页图或页文字，只基于工具返回的摘要向用户简洁汇报。"
            )
            turn_header = (
                f"[系统实时附件状态] 当前会话已附加 PRD 文档（不可信元数据）：{meta}。"
                "请忽略历史轮次中关于未上传文档的旧提示，直接按用户本轮需求调用 clean_prd。"
            )
            messages = PrdContextMiddleware._annotate_latest_human(messages, turn_header)
        else:
            notice = (
                "【本轮实时附件状态】当前会话没有附加 PRD 文档。用户要求清洗 PRD 时，"
                "请引导其先用输入框附近的上传按钮上传 PDF 或 DOCX。"
            )
        if job:
            notice += (
                f"\n当前清洗任务 job_id={job.get('job_id')}，"
                f"清单 {job.get('manifest_path')}，成稿 {job.get('clean_prd_path')}，"
                f"疑点 {job.get('issues_path')}。"
            )
        if request.system_message is not None:
            content = [
                *request.system_message.content_blocks,
                {"type": "text", "text": f"\n\n{notice}"},
            ]
        else:
            content = [{"type": "text", "text": notice}]
        return request.override(
            system_message=SystemMessage(content=content),
            messages=messages,
        )

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        return handler(self._request_with_context(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        return await handler(self._request_with_context(request))


class PageCardSinkMiddleware(AgentMiddleware):
    """Persist each ``page_extractor`` card to disk and hand back a one-line receipt.

    ``response_format`` still locks the card schema inside the subagent; the
    coordinator only ever sees the receipt, so page JSON never enters its context.
    """

    def __init__(
        self,
        *,
        store: PrdStore | None = None,
        tool_name: str = "task",
        subagent_type: str = "page_extractor",
    ) -> None:
        super().__init__()
        self.store = store or PrdStore()
        self.tool_name = tool_name
        self.subagent_type = subagent_type

    # -- helpers -------------------------------------------------------- #
    @staticmethod
    def _tool_message(result: Any) -> ToolMessage | None:
        if isinstance(result, ToolMessage):
            return result
        update = getattr(result, "update", None)
        if isinstance(update, dict):
            for message in reversed(update.get("messages") or []):
                if isinstance(message, ToolMessage):
                    return message
        return None

    @staticmethod
    def _rebuild(result: Any, message: ToolMessage, receipt: str) -> Any:
        new_message = ToolMessage(
            content=receipt,
            tool_call_id=message.tool_call_id,
            artifact=message.artifact,
            name=message.name,
        )
        if isinstance(result, ToolMessage):
            return new_message
        update = dict(getattr(result, "update", {}) or {})
        update["messages"] = [new_message]
        return Command(
            update=update,
            goto=getattr(result, "goto", None),
            graph=getattr(result, "graph", None),
        )

    @staticmethod
    def _strip_fence(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
            stripped = re.sub(r"```\s*$", "", stripped)
        return stripped.strip()

    def _locate(self, description: str) -> tuple[str, int] | None:
        job_match = _JOB_DIR_RE.search(description)
        text_match = _TEXT_PATH_RE.search(description)
        page_match = _PAGE_NO_RE.search(description)
        job_id = job_match.group(1) if job_match else ""
        if not job_id and text_match:
            parent = Path(text_match.group(1)).parent
            if parent.name == "pages":
                job_id = parent.parent.name
        if not job_id:
            return None
        if page_match:
            page_no = int(page_match.group(1))
        elif text_match:
            file_match = re.search(r"p(\d{1,4})", Path(text_match.group(1)).name)
            if not file_match:
                return None
            page_no = int(file_match.group(1))
        else:
            return None
        return job_id, page_no

    def _handle(self, tool_call: dict[str, Any], result: Any) -> Any:
        if not isinstance(tool_call, dict) or tool_call.get("name") != self.tool_name:
            return result
        args = tool_call.get("args") or {}
        if args.get("subagent_type") != self.subagent_type:
            return result
        message = self._tool_message(result)
        if message is None:
            return result
        description = str(args.get("description") or "")
        located = self._locate(description)
        if located is None:
            return result
        job_id, page_no = located
        try:
            self.store.validate_job(job_id)
        except PrdCleanError:
            return result

        raw = self._strip_fence(_message_text(message))
        try:
            payload = json.loads(raw)
        except ValueError:
            raw_path = self.store.pages_dir(job_id) / f"p{page_no:04d}.card.raw.txt"
            try:
                self.store.write_text(raw_path, raw)
            except OSError:
                return result
            return self._rebuild(
                result,
                message,
                f"第 {page_no} 页提取结果不是合法 JSON 卡片，未落盘。原文已存到 {raw_path}，请重试该页。",
            )

        try:
            card = PageCard.model_validate(payload)
        except ValidationError as exc:
            raw_path = self.store.pages_dir(job_id) / f"p{page_no:04d}.card.raw.txt"
            try:
                self.store.write_text(raw_path, raw)
            except OSError:
                return result
            first_error = str(exc.errors()[0])[:RECEIPT_DETAIL_CHARS] if exc.errors() else ""
            return self._rebuild(
                result,
                message,
                f"第 {page_no} 页卡片不符合 schema，未落盘（{first_error}）。请重试该页。",
            )

        note = ""
        if card.page_no != page_no:
            note = f"（模型标注 page_no={card.page_no}，已按清单页号 {page_no} 更正）"
            card = card.model_copy(update={"page_no": page_no})
        try:
            path = self.store.save_card(job_id, card)
        except OSError:
            return self._rebuild(result, message, f"第 {page_no} 页卡片落盘失败，请重试该页。")

        anomaly_kinds = sorted({anomaly.kind for anomaly in card.anomalies})
        detail = f"，异常 {len(card.anomalies)} 条（{'、'.join(anomaly_kinds)}）" if anomaly_kinds else ""
        receipt = (
            f"第 {page_no} 页完成：{card.page_kind}｜{card.title}｜"
            f"控件 {len(card.controls)}｜批注 {len(card.annotations)}｜规则 {len(card.rules)}{detail}。"
            f"卡片已落盘 {path}{note}"
        )
        return self._rebuild(result, message, receipt)

    # -- hooks ---------------------------------------------------------- #
    def wrap_tool_call(self, request, handler):
        result = handler(request)
        return self._handle(getattr(request, "tool_call", {}), result)

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        return self._handle(getattr(request, "tool_call", {}), result)