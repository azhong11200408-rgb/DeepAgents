"""Local text parsing and remote docling-serve conversion."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit

import httpx

from case_agent.errors import CaseAgentError
from case_agent.schemas import (
    EXTENSIONS,
    MAX_DOCUMENT_CHARS,
    MAX_FILE_BYTES,
    ParsedDocument,
)
from case_agent.services.fast_parser import (
    VisionDescriber,
    try_parse_locally,
    vision_available,
)
from case_agent.services.storage import _safe_filename


_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

_IMAGE_SIGNATURES = (
    (".png", b"\x89PNG\r\n\x1a\n", "PNG"),
    (".jpg", b"\xff\xd8\xff", "JPEG"),
    (".jpeg", b"\xff\xd8\xff", "JPEG"),
    (".bmp", b"BM", "BMP"),
)


def validate_file(filename: str, content: bytes) -> str:
    name = _safe_filename(filename)
    extension = PurePosixPath(name).suffix.lower()
    if extension not in EXTENSIONS:
        supported = "、".join(sorted(EXTENSIONS))
        raise CaseAgentError("unsupported_format", f"不支持的文件格式，请上传：{supported}。", 415)
    if not content:
        raise CaseAgentError("empty_file", "上传的文件为空。", 400)
    if len(content) > MAX_FILE_BYTES:
        raise CaseAgentError("file_too_large", "文件不能超过 20 MiB。", 413)
    if extension == ".pdf" and not content.startswith(b"%PDF"):
        raise CaseAgentError("invalid_file", "PDF 文件内容无效。", 422)
    if extension in {".docx", ".xlsx", ".pptx"} and not content.startswith(b"PK\x03\x04"):
        raise CaseAgentError("invalid_file", "Office 文件内容无效或文件已损坏。", 422)
    for image_extension, signature, label in _IMAGE_SIGNATURES:
        if extension == image_extension and not content.startswith(signature):
            raise CaseAgentError("invalid_file", f"{label} 图片内容无效或文件已损坏。", 422)
    if extension == ".webp" and not (content.startswith(b"RIFF") and content[8:12] == b"WEBP"):
        raise CaseAgentError("invalid_file", "WEBP 图片内容无效或文件已损坏。", 422)
    return name


def decode_text(content: bytes) -> str:
    try:
        encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        text = content.decode(encoding)
    except UnicodeError as exc:
        raise CaseAgentError(
            "text_encoding",
            "文本文件请使用 UTF-8，或带 BOM 的 UTF-16 编码。",
            422,
        ) from exc
    if not text.strip() or "\x00" in text:
        raise CaseAgentError("invalid_text", "文件中没有可用文本。", 422)
    return text.strip()


def _env_flag(name: str, default: bool) -> bool:
    """Read a boolean switch from the environment; unset/blank falls back to the default."""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw not in {"0", "false", "no", "off"}


def _merge_picture_descriptions(markdown: str, json_content: object) -> str:
    """Append VLM picture descriptions with page provenance to Markdown."""
    if not isinstance(json_content, dict):
        return markdown
    pictures = json_content.get("pictures")
    if not isinstance(pictures, list):
        return markdown

    sections: list[str] = []
    for index, picture in enumerate(pictures, 1):
        if not isinstance(picture, dict):
            continue
        meta = picture.get("meta")
        description_meta = meta.get("description") if isinstance(meta, dict) else None
        description = (
            description_meta.get("text")
            if isinstance(description_meta, dict)
            else None
        )
        if not isinstance(description, str) or not description.strip():
            continue
        text = description.strip()
        if text in markdown:
            continue

        page_no = None
        prov = picture.get("prov")
        if prov and isinstance(prov, list) and isinstance(prov[0], dict):
            candidate = prov[0].get("page_no")
            if isinstance(candidate, int):
                page_no = candidate
        location = f"第 {page_no} 页" if page_no is not None else "未标注页码"
        sections.append(f"## {location}图片 {index} 的多模态描述\n\n{text}")

    if not sections:
        return markdown
    return markdown.rstrip() + "\n\n" + "\n\n".join(sections) + "\n"


class DocumentParser:
    """Parse text locally and other supported formats with docling-serve."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        poll_interval: float = 2.0,
        timeout: float | None = None,
        parser_mode: str | None = None,
        vision_describer: VisionDescriber | None = None,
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
            raise CaseAgentError("docling_config", "DOCLING_BASE_URL 配置无效。", 503)
        self.timeout = float(timeout if timeout is not None else os.getenv("DOCLING_TIMEOUT_SECONDS", "300"))
        if not 0 < self.timeout <= 1800:
            raise CaseAgentError("docling_config", "Docling 超时时间必须在 0–1800 秒之间。", 503)
        self.client = client
        self.poll_interval = poll_interval
        raw_mode = (parser_mode or os.getenv("CASE_PARSER_MODE", "auto")).strip().lower()
        self.parser_mode = raw_mode if raw_mode in {"auto", "local", "docling"} else "auto"
        self.vision_describer = vision_describer
        self.ocr_preset = os.getenv("DOCLING_OCR_PRESET", "rapidocr_zh").strip() or "rapidocr_zh"
        self.picture_description_preset = (
            os.getenv("DOCLING_PICTURE_DESCRIPTION_PRESET", "default").strip() or "default"
        )
        self.do_picture_description = _env_flag("DOCLING_DO_PICTURE_DESCRIPTION", True)
        default_scale = "1.25" if self.picture_description_preset == "travel_qwen_fast" else "2.0"
        self.images_scale = float(os.getenv("DOCLING_IMAGES_SCALE", default_scale))
        if not 0.5 <= self.images_scale <= 4:
            raise CaseAgentError("docling_config", "DOCLING_IMAGES_SCALE 必须在 0.5–4 之间。", 503)
        self.picture_area_threshold = os.getenv("DOCLING_PICTURE_AREA_THRESHOLD", "0.05").strip()

    def _prefer_local_fast(self, extension: str) -> bool:
        if self.client is not None or self.parser_mode == "docling":
            return False
        if extension == ".xlsx":
            return True
        if extension == ".docx" and not self.do_picture_description:
            return True
        if extension in {".pdf", ".docx", ".pptx"}:
            return (not self.do_picture_description) or self.vision_describer is not None or vision_available()
        return self.vision_describer is not None or vision_available()

    def cache_key(self, filename: str, content: bytes) -> str:
        """Identify equivalent source bytes and the parsing settings that affect output."""
        extension = PurePosixPath(filename).suffix.lower()
        if extension in {".md", ".txt"}:
            profile = {"parser": "local", "version": 1}
        elif self._prefer_local_fast(extension):
            vision_model = (
                self.vision_describer.model_name
                if self.vision_describer is not None
                else (os.getenv("CASE_VISION_MODEL", "").strip() or os.getenv("PRD_VISION_MODEL", "").strip())
            )
            profile = {
                "parser": "local_fast",
                "version": 3,
                "ext": extension,
                "do_picture_description": self.do_picture_description,
                "vision_model": vision_model if self.do_picture_description else "",
            }
        else:
            profile = {
                "parser": "docling",
                "version": 2,
                "ocr": self.ocr_preset,
                "picture_description": self.picture_description_preset,
                "do_picture_description": self.do_picture_description,
                "images_scale": self.images_scale,
                "picture_area_threshold": self.picture_area_threshold,
            }
        serialized = json.dumps(profile, ensure_ascii=False, sort_keys=True).encode("utf-8")
        profile_hash = hashlib.sha256(serialized).hexdigest()[:16]
        return f"{hashlib.sha256(content).hexdigest()}-{profile_hash}"

    @staticmethod
    def _report(progress: Callable[[dict], None] | None, stage: str, **details) -> None:
        if progress is not None:
            progress({"stage": stage, **details})

    async def convert(
        self,
        filename: str,
        content: bytes,
        progress: Callable[[dict], None] | None = None,
    ) -> ParsedDocument:
        name = validate_file(filename, content)
        extension = PurePosixPath(name).suffix.lower()
        if extension in {".md", ".txt"}:
            markdown = decode_text(content)
        else:
            local_markdown: str | None = None
            if self.client is None and self.parser_mode != "docling":
                local_markdown = await try_parse_locally(
                    name,
                    content,
                    do_picture_description=self.do_picture_description,
                    progress=progress,
                    describer=self.vision_describer,
                )
                if local_markdown is None and self.parser_mode == "local":
                    raise CaseAgentError(
                        "local_parser_unavailable",
                        f"本地模式无法解析 {extension}（缺少 Office 转换器或视觉模型配置），请改用 CASE_PARSER_MODE=auto。",
                        503,
                    )
            if local_markdown is not None:
                markdown = local_markdown
            else:
                markdown = await self._remote_markdown(name, content, progress)
        if len(markdown) > MAX_DOCUMENT_CHARS:
            raise CaseAgentError(
                "document_too_large",
                f"解析后的文档超过 {MAX_DOCUMENT_CHARS:,} 字符，请按业务模块拆分后重试。",
                413,
            )
        return ParsedDocument(filename=name, markdown=markdown.strip())

    async def _remote_markdown(
        self,
        filename: str,
        content: bytes,
        progress: Callable[[dict], None] | None = None,
    ) -> str:
        extension = PurePosixPath(filename).suffix.lower()
        headers = {"Accept": "application/json"}
        if api_key := os.getenv("DOCLING_API_KEY", "").strip():
            headers["X-Api-Key"] = api_key
        try:
            async with asyncio.timeout(self.timeout):
                if self.client is not None:
                    result = await self._convert(
                        self.client, headers, filename, content, extension, progress
                    )
                else:
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(60, connect=10),
                        trust_env=False,
                    ) as client:
                        result = await self._convert(
                            client, headers, filename, content, extension, progress
                        )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise CaseAgentError("docling_timeout", "文档解析超时，请重试或拆分文档。", 504) from exc
        except httpx.RequestError as exc:
            raise CaseAgentError(
                "docling_unavailable",
                "无法连接 docling-serve，请检查服务地址和网络。",
                503,
            ) from exc

        if result.get("status") == "partial_success":
            raise CaseAgentError("docling_partial", "文档只解析成功了一部分，请检查后重试。", 422)
        if result.get("status") != "success":
            raise CaseAgentError("docling_failed", "docling-serve 无法转换该文档。", 422)
        document = result.get("document")
        if not isinstance(document, dict):
            document = {}
        markdown = document.get("md_content")
        if not isinstance(markdown, str):
            markdown = ""
        if self.do_picture_description:
            markdown = _merge_picture_descriptions(markdown, document.get("json_content"))
        if not markdown.strip():
            raise CaseAgentError("empty_document", "解析结果中没有可读文本。", 422)
        return markdown.strip()

    async def _request(self, client: httpx.AsyncClient, method: str, path: str, headers: dict, **kwargs) -> dict:
        response = await client.request(method, self.base_url + path, headers=headers, **kwargs)
        if response.status_code in {401, 403}:
            raise CaseAgentError("docling_auth", "docling-serve 身份认证失败。", 503)
        if response.status_code in {400, 413, 415, 422}:
            raise CaseAgentError("docling_rejected", "docling-serve 拒绝了该文件或转换参数。", 422)
        if response.status_code >= 400:
            raise CaseAgentError("docling_unavailable", "docling-serve 请求失败，请检查服务状态。", 503)
        try:
            data = response.json()
        except ValueError as exc:
            raise CaseAgentError("docling_invalid_response", "docling-serve 返回了无效响应。", 502) from exc
        if not isinstance(data, dict):
            raise CaseAgentError("docling_invalid_response", "docling-serve 返回了无效响应。", 502)
        return data

    async def _convert(
        self,
        client: httpx.AsyncClient,
        headers: dict,
        filename: str,
        content: bytes,
        extension: str,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        self._report(progress, "parsing", detail="正在提交文档并准备文本、版面解析")
        task = await self._request(
            client,
            "POST",
            "/v1/convert/file/async",
            headers,
            files=[
                ("to_formats", (None, "md")),
                ("to_formats", (None, "json")),
                ("pipeline", (None, "standard")),
                ("do_ocr", (None, "true")),
                ("force_ocr", (None, "false")),
                (
                    "ocr_preset",
                    (None, self.ocr_preset),
                ),
                ("do_picture_description", (None, "true" if self.do_picture_description else "false")),
                (
                    "picture_description_preset",
                    (None, self.picture_description_preset),
                ),
                ("picture_description_area_threshold", (None, self.picture_area_threshold)),
                ("include_images", (None, "true")),
                ("images_scale", (None, str(self.images_scale))),
                ("image_export_mode", (None, "placeholder")),
                ("target_type", (None, "inbody")),
                ("document_timeout", (None, str(self.timeout))),
                ("abort_on_error", (None, "true")),
                (
                    "files",
                    (f"document{extension}", content, _MIME_TYPES[extension]),
                ),
            ],
        )
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise CaseAgentError("docling_invalid_response", "docling-serve 未返回任务 ID。", 502)
        status_path = f"/v1/status/poll/{quote(task_id, safe='')}"
        self._report(
            progress,
            "understanding",
            detail="文档已接收，正在进行 OCR、版面分析与图片理解",
            elapsed_seconds=0,
        )
        started_at = time.monotonic()
        step = 0
        while task.get("task_status") in {"pending", "started"}:
            if self.poll_interval > 0:
                await asyncio.sleep(min(self.poll_interval, 0.5 * (1.5**step)))
            step += 1
            task = await self._request(client, "GET", status_path, headers)
            self._report(
                progress,
                "understanding",
                detail="正在进行 OCR、版面分析与图片理解",
                elapsed_seconds=int(time.monotonic() - started_at),
            )
        if task.get("task_status") == "partial_success":
            raise CaseAgentError("docling_partial", "文档只解析成功了一部分，请检查后重试。", 422)
        if task.get("task_status") != "success":
            raise CaseAgentError("docling_failed", "docling-serve 无法转换该文档。", 422)
        return await self._request(client, "GET", f"/v1/result/{quote(task_id, safe='')}", headers)
