"""Custom HTTP API mounted by LangGraph for uploads and suite downloads."""

from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from case_agent.errors import CaseAgentError
from case_agent.schemas import EXTENSIONS, MAX_FILE_BYTES
from case_agent.services.exporter import suite_to_markdown, suite_to_xlsx, suite_to_xmind
from case_agent.services.parser import validate_file
from case_agent.services.storage import DocumentStore


logger = logging.getLogger(__name__)
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024
store = DocumentStore()


def _error(exc: CaseAgentError) -> JSONResponse:
    return JSONResponse({"error": exc.payload()}, status_code=exc.status)


async def _read_bounded_body(request: Request) -> bytes:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise CaseAgentError("file_too_large", "上传请求不能超过 20 MiB。", 413)
        chunks.append(chunk)
    return b"".join(chunks)


async def upload_document(request: Request) -> JSONResponse:
    try:
        async with asyncio.timeout(60):
            body = await _read_bounded_body(request)

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        parsed_request = Request(request.scope, receive)
        async with parsed_request.form(max_files=1, max_fields=0, max_part_size=1024) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise CaseAgentError("missing_file", "请选择一个文件上传。", 400)
            content = await upload.read(MAX_FILE_BYTES + 1)
            filename = validate_file(upload.filename or "", content)
        metadata = store.save_document(filename, content)
        return JSONResponse({"success": True, **metadata}, status_code=201)
    except CaseAgentError as exc:
        return _error(exc)
    except TimeoutError:
        return _error(CaseAgentError("upload_timeout", "文件上传超时，请重试。", 408))
    except (HTTPException, ValueError):
        return _error(CaseAgentError("invalid_upload", "上传请求无效，请选择单个文件。", 400))
    except Exception:
        logger.exception("Document upload failed")
        return _error(CaseAgentError("upload_failed", "文件保存失败，请稍后重试。", 500))


async def capabilities(_: Request) -> JSONResponse:
    return JSONResponse(
        {
            "extensions": sorted(EXTENSIONS),
            "max_file_bytes": MAX_FILE_BYTES,
            "exports": ["xmind", "xlsx", "json", "md"],
            "schema_version": "1.0",
        }
    )


async def get_test_suite(request: Request) -> JSONResponse:
    try:
        suite = store.get_suite(request.path_params["suite_id"])
        return JSONResponse(suite.model_dump(mode="json"))
    except CaseAgentError as exc:
        return _error(exc)


def _download_headers(title: str, extension: str) -> dict[str, str]:
    basename = "".join(char for char in title if char not in {'\\', '/', ':', '*', '?', '"', '<', '>', '|'}).strip()
    basename = (basename or "test-cases")[:120]
    encoded = quote(f"{basename}.{extension}")
    return {
        "Content-Disposition": f"attachment; filename=\"test-cases.{extension}\"; filename*=UTF-8''{encoded}",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }


async def download_test_suite(request: Request) -> Response:
    try:
        suite = store.get_suite(request.path_params["suite_id"])
        export_format = request.query_params.get("format", "xlsx").lower()
        if export_format == "json":
            content = json.dumps(suite.model_dump(mode="json"), ensure_ascii=False, indent=2).encode("utf-8")
            media_type = "application/json; charset=utf-8"
        elif export_format == "md":
            content = suite_to_markdown(suite).encode("utf-8")
            media_type = "text/markdown; charset=utf-8"
        elif export_format == "xlsx":
            content = await asyncio.to_thread(suite_to_xlsx, suite)
            media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        elif export_format == "xmind":
            content = await asyncio.to_thread(suite_to_xmind, suite)
            media_type = "application/vnd.xmind.workbook"
        else:
            raise CaseAgentError("invalid_export", "仅支持 xmind、xlsx、json、md 导出格式。", 400)
        return Response(
            content,
            media_type=media_type,
            headers=_download_headers(suite.title, export_format),
        )
    except CaseAgentError as exc:
        return _error(exc)
    except Exception:
        logger.exception("Test suite export failed")
        return _error(CaseAgentError("export_failed", "导出失败，请稍后重试。", 500))


def create_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/documents/upload", upload_document, methods=["POST"]),
            Route("/documents/capabilities", capabilities, methods=["GET"]),
            Route("/test-suites/{suite_id}", get_test_suite, methods=["GET"]),
            Route("/test-suites/{suite_id}/download", download_test_suite, methods=["GET"]),
        ]
    )


app = create_app()
