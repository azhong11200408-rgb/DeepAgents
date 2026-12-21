"""docling-serve client that exports one full-page image per page.

Deliberately pinned configuration:

* ``do_picture_description=False`` — picture descriptions crop the prototype
  screenshot away from the external arrow annotations and describe avatars or
  sample photos, which is exactly the noise this module removes.
* ``include_page_images=True`` + ``image_export_mode=embedded`` — the whole page
  (phone frame *and* the annotations around it) comes back as one PNG.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from prd_cleaner.errors import PrdCleanError


_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
DEFAULT_IMAGES_SCALE = 2.0
MAX_IMAGES_SCALE = 2.0


@dataclass
class DoclingPages:
    json_content: dict[str, Any]
    page_images: dict[int, bytes] = field(default_factory=dict)
    page_count: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def decode_data_uri(uri: str) -> bytes | None:
    if not isinstance(uri, str) or not uri.startswith("data:"):
        return None
    try:
        header, payload = uri.split(",", 1)
    except ValueError:
        return None
    if ";base64" not in header:
        return None
    try:
        return base64.b64decode(payload)
    except (ValueError, TypeError):
        return None


class DoclingPageClient:
    """Convert one document into per-page images plus the structured JSON."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        poll_interval: float = 2.0,
        timeout: float | None = None,
        images_scale: float | None = None,
        ocr_preset: str | None = None,
        table_mode: str | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("DOCLING_BASE_URL", "http://127.0.0.1:5001")).rstrip("/")
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise PrdCleanError("docling_config", "DOCLING_BASE_URL 配置无效。", 503)
        self.api_key = (api_key if api_key is not None else os.getenv("DOCLING_API_KEY", "")).strip()
        if timeout is not None:
            self.timeout = float(timeout)
        else:
            self.timeout = float(
                os.getenv("PRD_DOCLING_TIMEOUT_SECONDS")
                or os.getenv("DOCLING_TIMEOUT_SECONDS", "1800")
            )
        if not 0 < self.timeout <= 3600:
            raise PrdCleanError("docling_config", "Docling 超时时间必须在 0–3600 秒之间。", 503)
        scale = images_scale if images_scale is not None else os.getenv("PRD_IMAGES_SCALE", "2.0")
        self.images_scale = min(float(scale), MAX_IMAGES_SCALE)
        if self.images_scale < 1.0:
            raise PrdCleanError("docling_config", "PRD_IMAGES_SCALE 不能小于 1.0。", 503)
        self.ocr_preset = (
            ocr_preset or os.getenv("DOCLING_OCR_PRESET", "rapidocr_zh")
        ).strip() or "rapidocr_zh"
        self.table_mode = (table_mode or os.getenv("PRD_TABLE_MODE", "fast")).strip() or "fast"
        raw_table = os.getenv("PRD_DOCLING_TABLE_STRUCTURE", "false").strip().lower()
        self.do_table_structure = raw_table not in {"0", "false", "no", "off"}
        self.poll_interval = poll_interval
        self.client = client

    # ------------------------------------------------------------------ #
    # request building (pure, unit-tested)
    # ------------------------------------------------------------------ #
    def build_form(self, filename: str, content: bytes) -> list[tuple[str, tuple]]:
        suffix = os.path.splitext(filename)[1].lower()
        mime = _MIME_TYPES.get(suffix, "application/octet-stream")
        return [
            ("to_formats", (None, "json")),
            ("pipeline", (None, "standard")),
            ("do_ocr", (None, "true")),
            ("force_ocr", (None, "false")),
            ("ocr_preset", (None, self.ocr_preset)),
            # 关键 1：绝不生成图片描述
            ("do_picture_description", (None, "false")),
            ("do_picture_classification", (None, "false")),
            ("do_chart_extraction", (None, "false")),
            ("do_table_structure", (None, "true" if self.do_table_structure else "false")),
            ("table_mode", (None, self.table_mode)),
            # 关键 2：导出每页完整高清整页图
            ("include_images", (None, "true")),
            ("include_page_images", (None, "true")),
            ("image_export_mode", (None, "embedded")),
            ("images_scale", (None, f"{self.images_scale:g}")),
            ("abort_on_error", (None, "false")),
            ("document_timeout", (None, str(int(self.timeout)))),
            ("files", (f"document{suffix}", content, mime)),
        ]

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        return headers

    # ------------------------------------------------------------------ #
    # transport
    # ------------------------------------------------------------------ #
    async def _request(
        self,
        client: httpx.AsyncClient,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            response = await client.request(
                method, self.base_url + path, headers=self._headers(), **kwargs
            )
        except httpx.RequestError as exc:
            raise PrdCleanError(
                "docling_unavailable", "无法连接 docling-serve，请检查服务地址和网络。", 503
            ) from exc
        if response.status_code in {401, 403}:
            raise PrdCleanError("docling_auth", "docling-serve 身份认证失败。", 503)
        if response.status_code in {400, 413, 415, 422}:
            raise PrdCleanError("docling_rejected", "docling-serve 拒绝了该文件或转换参数。", 422)
        if response.status_code >= 400:
            raise PrdCleanError("docling_unavailable", "docling-serve 请求失败，请检查服务状态。", 503)
        try:
            data = response.json()
        except ValueError as exc:
            raise PrdCleanError("docling_invalid_response", "docling-serve 返回了无效响应。", 502) from exc
        if not isinstance(data, dict):
            raise PrdCleanError("docling_invalid_response", "docling-serve 返回了无效响应。", 502)
        return data

    async def convert(self, filename: str, content: bytes) -> DoclingPages:
        if not content:
            raise PrdCleanError("empty_file", "文件内容为空。", 400)
        try:
            async with asyncio.timeout(self.timeout + 60):
                if self.client is not None:
                    result = await self._convert(self.client, filename, content)
                else:
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(120, connect=15),
                        trust_env=False,
                    ) as client:
                        result = await self._convert(client, filename, content)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise PrdCleanError("docling_timeout", "文档转换超时，请重试或拆分文档。", 504) from exc
        return parse_result(result)

    async def _convert(
        self,
        client: httpx.AsyncClient,
        filename: str,
        content: bytes,
    ) -> dict[str, Any]:
        task = await self._request(
            client,
            "POST",
            "/v1/convert/file/async",
            files=self.build_form(filename, content),
        )
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise PrdCleanError("docling_invalid_response", "docling-serve 未返回任务 ID。", 502)
        status_path = f"/v1/status/poll/{quote(task_id, safe='')}"
        started = time.monotonic()
        step = 0
        while task.get("task_status") in {"pending", "started"}:
            if time.monotonic() - started > self.timeout:
                raise PrdCleanError("docling_timeout", "文档转换超时，请重试或拆分文档。", 504)
            if self.poll_interval > 0:
                # 渐进式轮询：前几次更密以减少短文档尾延迟，长任务回落到 poll_interval
                wait = min(self.poll_interval, 0.5 * (1.5**step))
                await asyncio.sleep(wait)
            step += 1
            task = await self._request(client, "GET", status_path)
        if task.get("task_status") != "success":
            raise PrdCleanError("docling_failed", "docling-serve 无法转换该文档。", 422)
        return await self._request(client, "GET", f"/v1/result/{quote(task_id, safe='')}")


def parse_result(result: dict[str, Any]) -> DoclingPages:
    status = result.get("status")
    if status not in {"success", None}:
        raise PrdCleanError("docling_failed", "docling-serve 无法转换该文档。", 422)
    document = result.get("document")
    if not isinstance(document, dict):
        raise PrdCleanError("docling_invalid_response", "docling-serve 返回缺少 document 字段。", 502)
    json_content = document.get("json_content")
    if not isinstance(json_content, dict):
        raise PrdCleanError(
            "docling_invalid_response", "转换结果缺少结构化 JSON，请勿关闭 json 输出格式。", 502
        )

    pages = json_content.get("pages")
    images: dict[int, bytes] = {}
    if isinstance(pages, dict):
        for key, page in pages.items():
            uri = ""
            if isinstance(page, dict):
                image = page.get("image")
                if isinstance(image, dict):
                    uri = image.get("uri") or ""
            data = decode_data_uri(uri)
            if data:
                try:
                    images[int(key)] = data
                except (TypeError, ValueError):
                    continue
    if not images:
        raise PrdCleanError(
            "docling_no_page_images",
            "docling-serve 没有返回整页图，请确认服务支持 include_page_images 且已开启 embedded 导出。",
            502,
        )
    page_count = len(pages) if isinstance(pages, dict) and pages else max(images)
    return DoclingPages(
        json_content=json_content,
        page_images=images,
        page_count=max(page_count, max(images)),
        meta={
            "images_scale": None,
            "page_images": len(images),
            "processing_time": result.get("processing_time"),
        },
    )