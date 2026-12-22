"""Custom HTTP API mounted by LangGraph for uploads and suite downloads."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from urllib.parse import quote

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from case_agent.errors import CaseAgentError
from case_agent.schemas import EXTENSIONS, MAX_FILE_BYTES, TestSuite, TestSuiteUpdate
from case_agent.services.exporter import suite_to_markdown, suite_to_xlsx, suite_to_xmind
from case_agent.services.parser import validate_file
from case_agent.services.run_logs import (
    format_logs_as_text,
    install_run_log_handler,
    run_log_store,
)
from case_agent.services.skills_loader import (
    get_skill_detail as load_skill_detail,
    list_available_skills,
)
from case_agent.services.storage import DocumentStore
from case_agent.services.suite_auditor import audit_test_suite
from prd_cleaner.errors import PrdCleanError
from prd_cleaner.services.storage import PrdStore, clean_prd_to_markdown


logger = logging.getLogger(__name__)
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024
MAX_SUITE_UPDATE_BYTES = 10 * 1024 * 1024
store = DocumentStore()
# 与 prd_cleaner/tools.py 共用同一套根目录解析（PRD_CLEAN_DATA_DIR / CASE_AGENT_DATA_DIR / .data）
prd_store = PrdStore()
log_store = run_log_store
install_run_log_handler(log_store)


def _error(exc: CaseAgentError) -> JSONResponse:
    return JSONResponse({"error": exc.payload()}, status_code=exc.status)


def _prd_error(exc: PrdCleanError) -> JSONResponse:
    return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)


def _prd_not_found(job_id: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": "not_found", "message": f"清洗任务 {job_id} 不存在。"}},
        status_code=404,
    )


def _prd_attachment_headers(filename: str, media_type: str) -> dict[str, str]:
    encoded = quote(filename)
    return {
        "Content-Type": media_type,
        "Content-Disposition": f"attachment; filename=\"download\"; filename*=UTF-8''{encoded}",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }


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


async def get_skills(_: Request) -> JSONResponse:
    return JSONResponse({"skills": list_available_skills()})


async def get_skill_detail(request: Request) -> JSONResponse:
    name = request.path_params["name"]
    detail = load_skill_detail(name)
    if detail is None:
        return _error(CaseAgentError("not_found", f"技能 {name} 不存在。", 404))
    return JSONResponse(detail)


async def get_test_suite(request: Request) -> JSONResponse:
    try:
        suite = store.get_suite(request.path_params["suite_id"])
        return JSONResponse(suite.model_dump(mode="json"))
    except CaseAgentError as exc:
        return _error(exc)


async def _read_bounded_json(request: Request, max_bytes: int) -> object:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise CaseAgentError("payload_too_large", "请求体过大，无法保存。", 413)
        chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaseAgentError("invalid_json", "请求体不是有效的 JSON 数据。", 400) from exc


def _validate_suite_integrity(payload: TestSuiteUpdate) -> None:
    point_ids: set[str] = set()
    for point in payload.points:
        pid = point.id.strip()
        if not pid:
            raise CaseAgentError("invalid_point_id", "测试点 ID 不能为空。", 400)
        if pid in point_ids:
            raise CaseAgentError("duplicate_point_id", f"测试点 ID 重复：{pid}。", 400)
        point_ids.add(pid)

    case_ids: set[str] = set()
    for case in payload.cases:
        cid = case.id.strip()
        if not cid:
            raise CaseAgentError("invalid_case_id", "用例 ID 不能为空。", 400)
        if cid in case_ids:
            raise CaseAgentError("duplicate_case_id", f"用例 ID 重复：{cid}。", 400)
        case_ids.add(cid)
        if case.point_id not in point_ids:
            raise CaseAgentError(
                "invalid_point_ref",
                f"用例 {cid} 关联的测试点 {case.point_id} 不存在。",
                400,
            )


async def update_test_suite(request: Request) -> JSONResponse:
    try:
        suite_id = request.path_params["suite_id"]
        existing = store.get_suite(suite_id)
        raw = await _read_bounded_json(request, MAX_SUITE_UPDATE_BYTES)
        try:
            payload = TestSuiteUpdate.model_validate(raw)
        except ValidationError as exc:
            first = exc.errors(include_url=False)[0] if exc.errors() else None
            loc = ".".join(str(part) for part in first["loc"]) if first else ""
            msg = first["msg"] if first else "格式错误"
            raise CaseAgentError(
                "invalid_suite_payload",
                f"测试套件数据校验失败（{loc}：{msg}）。" if loc else f"测试套件数据校验失败：{msg}。",
                422,
            ) from exc

        _validate_suite_integrity(payload)
        cleaned_questions = [q.strip() for q in payload.open_questions if isinstance(q, str) and q.strip()]
        updated = TestSuite.model_validate(
            {
                **existing.model_dump(mode="python"),
                "title": payload.title if payload.title is not None else existing.title,
                "points": [p.model_dump(mode="python") for p in payload.points],
                "cases": [c.model_dump(mode="python") for c in payload.cases],
                "open_questions": cleaned_questions,
            }
        )
        store.save_suite(updated)
        audit = audit_test_suite(updated)
        return JSONResponse(
            {
                "suite": updated.model_dump(mode="json"),
                "audit_summary": {
                    "quality_score": int(audit["quality_score"]),
                    "vague_expectation_case_count": int(audit["vague_expectation_case_count"]),
                    "duplicate_pair_count": int(audit["duplicate_pair_count"]),
                    "positive_only_count": len(audit["positive_only_point_ids"]),
                    "priority_status": audit["priority_health"]["status"],
                },
            }
        )
    except CaseAgentError as exc:
        return _error(exc)
    except Exception:
        logger.exception("Test suite update failed")
        return _error(CaseAgentError("save_failed", "测试套件保存失败，请稍后重试。", 500))


async def test_suite_endpoint(request: Request) -> JSONResponse:
    if request.method == "PUT":
        return await update_test_suite(request)
    return await get_test_suite(request)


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


def _prd_or_404(job_id: str) -> PrdCleanError | None:
    """Validate job id against path traversal; return an error when the job dir is missing."""
    prd_store.validate_job(job_id)
    if not prd_store.job_dir(job_id).is_dir():
        return PrdCleanError("not_found", f"清洗任务 {job_id} 不存在。", 404)
    return None


async def get_prd_clean_prd(request: Request) -> Response:
    job_id = request.path_params["job_id"]
    try:
        if (error := _prd_or_404(job_id)) is not None:
            return _prd_error(error)
        clean = prd_store.read_clean_prd(job_id)
        if clean is None:
            return _prd_not_found(job_id)
        export_format = request.query_params.get("format", "json").lower()
        download = request.query_params.get("download") == "1"
        if export_format == "md":
            body = clean_prd_to_markdown(clean, prd_store.read_issues(job_id)).encode("utf-8")
            media_type = "text/markdown; charset=utf-8"
        elif export_format == "json":
            body = json.dumps(clean.model_dump(mode="json"), ensure_ascii=False, indent=2).encode("utf-8")
            media_type = "application/json; charset=utf-8"
        else:
            return _error(CaseAgentError("invalid_export", "清洗成稿仅支持 json 或 md 格式。", 400))
        if not download:
            return Response(body, media_type=media_type)
        suffix = "md" if export_format == "md" else "json"
        return Response(
            body,
            headers=_prd_attachment_headers(f"{job_id}_clean_prd.{suffix}", media_type),
        )
    except PrdCleanError as exc:
        return _prd_error(exc)
    except Exception:
        logger.exception("Reading clean PRD failed")
        return _error(CaseAgentError("export_failed", "读取清洗成稿失败，请稍后重试。", 500))


async def get_prd_issues(request: Request) -> Response:
    job_id = request.path_params["job_id"]
    try:
        if (error := _prd_or_404(job_id)) is not None:
            return _prd_error(error)
        markdown = prd_store.read_issues(job_id)
        if markdown is None:
            return _prd_not_found(job_id)
        if request.query_params.get("download") == "1":
            return Response(
                markdown.encode("utf-8"),
                headers=_prd_attachment_headers(f"{job_id}_issues.md", "text/markdown; charset=utf-8"),
            )
        return JSONResponse({"job_id": job_id, "markdown": markdown})
    except PrdCleanError as exc:
        return _prd_error(exc)
    except Exception:
        logger.exception("Reading PRD issues failed")
        return _error(CaseAgentError("export_failed", "读取疑点清单失败，请稍后重试。", 500))


async def promote_prd_job(request: Request) -> JSONResponse:
    """Render clean_prd.json (+ optional issues) as Markdown and store it as a case-agent document."""
    job_id = request.path_params["job_id"]
    try:
        if (error := _prd_or_404(job_id)) is not None:
            return _prd_error(error)
        clean = prd_store.read_clean_prd(job_id)
        if clean is None:
            return _prd_not_found(job_id)
        markdown = clean_prd_to_markdown(clean, prd_store.read_issues(job_id))
        base = Path(clean.source.filename).stem or "prd"
        filename = validate_file(f"{base}_cleaned.md", markdown.encode("utf-8"))
        metadata = store.save_document(filename, markdown.encode("utf-8"))
        return JSONResponse({"success": True, **metadata}, status_code=201)
    except PrdCleanError as exc:
        return _prd_error(exc)
    except CaseAgentError as exc:
        return _error(exc)
    except Exception:
        logger.exception("Promoting PRD job to document failed")
        return _error(CaseAgentError("upload_failed", "生成清洗版文档失败，请稍后重试。", 500))


async def list_run_logs(request: Request) -> JSONResponse:
    status = request.query_params.get("status") or None
    try:
        limit = int(request.query_params.get("limit", "40"))
    except ValueError:
        limit = 40
    runs = log_store.list_runs(status=status, limit=limit)
    return JSONResponse({"runs": runs}, headers={"Cache-Control": "no-store"})


async def get_run_log_detail(request: Request) -> Response:
    run_id = request.path_params["run_id"]
    level = request.query_params.get("level") or None
    query = request.query_params.get("q") or None
    detail = log_store.get_run(run_id, level=level, query=query)
    if detail is None:
        return _error(CaseAgentError("log_not_found", f"找不到运行日志 {run_id}。", 404))
    if request.query_params.get("download") == "1":
        text = format_logs_as_text(detail["entries"], detail["summary"])
        return Response(
            text.encode("utf-8"),
            headers=_prd_attachment_headers(f"run_{detail['summary']['run_id']}.log", "text/plain; charset=utf-8"),
        )
    return JSONResponse(detail, headers={"Cache-Control": "no-store"})


async def get_server_logs(request: Request) -> Response:
    level = request.query_params.get("level") or None
    query = request.query_params.get("q") or None
    try:
        limit = int(request.query_params.get("limit", "200"))
    except ValueError:
        limit = 200
    entries = log_store.get_server_logs(level=level, query=query, limit=limit)
    if request.query_params.get("download") == "1":
        text = format_logs_as_text(entries)
        return Response(
            text.encode("utf-8"),
            headers=_prd_attachment_headers("deepagents_server.log", "text/plain; charset=utf-8"),
        )
    return JSONResponse({"entries": entries, "total": len(entries)}, headers={"Cache-Control": "no-store"})


def create_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/documents/upload", upload_document, methods=["POST"]),
            Route("/documents/capabilities", capabilities, methods=["GET"]),
            Route("/skills", get_skills, methods=["GET"]),
            Route("/skills/{name}", get_skill_detail, methods=["GET"]),
            Route("/test-suites/{suite_id}", test_suite_endpoint, methods=["GET", "PUT"]),
            Route("/test-suites/{suite_id}/download", download_test_suite, methods=["GET"]),
            Route("/prd-jobs/{job_id}/clean-prd", get_prd_clean_prd, methods=["GET"]),
            Route("/prd-jobs/{job_id}/issues", get_prd_issues, methods=["GET"]),
            Route("/prd-jobs/{job_id}/promote-to-document", promote_prd_job, methods=["POST"]),
            Route("/logs/runs", list_run_logs, methods=["GET"]),
            Route("/logs/runs/{run_id}", get_run_log_detail, methods=["GET"]),
            Route("/logs/server", get_server_logs, methods=["GET"]),
        ]
    )


app = create_app()
