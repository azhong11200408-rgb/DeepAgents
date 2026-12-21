"""Tests for the systematic optimization: PRD promotion loop, concurrency,
supplementation, audit summary, skill detail and exporter labels."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from openpyxl import load_workbook
from starlette.testclient import TestClient

from case_agent.api import app
from case_agent.errors import CaseAgentError
from case_agent.schemas import (
    MAX_DOCUMENT_CHARS,
    MAX_TEST_POINTS,
    Analysis,
    CaseBatch,
    ParsedDocument,
)
from case_agent.services.exporter import CATEGORY_LABELS, suite_to_markdown, suite_to_xlsx
from case_agent.services.generator import (
    CASE_POINT_BATCH_SIZE,
    QA_CONTEXT_CHARS,
    answer_question,
    dedup_key,
    generate_suite,
    select_qa_segments,
    split_document,
    supplement_suite,
)
from case_agent.services.parser import DocumentParser
from case_agent.services.skills_loader import get_skill_detail
from case_agent.services.storage import DocumentStore
from case_agent.tools import generate_test_cases, supplement_test_cases
from prd_cleaner.schemas import PageManifest
from prd_cleaner.services.storage import PrdStore, clean_prd_to_markdown
from prd_cleaner import tools as prd_tools
from prd_cleaner.tools import parse_prd
from tests.factories import make_metadata, make_suite


SOURCE = """# 登录需求
连续五次密码错误后锁定账户 30 分钟。
锁定期间禁止登录。
"""


def _clean_prd_payload() -> dict:
    return {
        "title": "社区 App PRD",
        "source": {"job_id": "prd_x", "filename": "prd.pdf", "page_count": 3, "kept_count": 2, "audit_model": "m"},
        "generated_at": "2026-01-01T00:00:00+00:00",
        "sections": [{"title": "帖子详情", "level": 1, "page_nos": [1, 2], "children": []}],
        "glossary": [{"canonical": "帖子详情页", "aliases": ["详情页"], "note": "含点赞区"}],
        "items": [
            {
                "id": "R-001",
                "page_nos": [1],
                "section": "帖子详情",
                "title": "点赞",
                "description": "点击 <点赞按钮> 后 <点赞数> +1。",
                "controls": [{"control": "<点赞按钮>", "action": "点击", "expected": "点赞数 +1", "origin": "inline"}],
                "rules": ["已点赞再次点击为取消"],
                "tags": ["SUSPECT_BUG"],
                "tag_reason": "点帖子正文跳个人主页",
            }
        ],
        "pages": [{"page_no": 1, "kind": "prototype", "title": "详情", "summary": "说明"}],
    }


class CleanPrdMarkdownTests(unittest.TestCase):
    def test_clean_prd_to_markdown_renders_all_sections(self):
        from prd_cleaner.schemas import CleanPRD

        clean = CleanPRD.model_validate(_clean_prd_payload())
        markdown = clean_prd_to_markdown(clean, "## 冲突\n- 3 页写暂未开发")
        self.assertTrue(markdown.startswith("# 社区 App PRD"))
        self.assertIn("## 来源概况", markdown)
        self.assertIn("- 原文件：prd.pdf", markdown)
        self.assertIn("## 章节结构", markdown)
        self.assertIn("- 帖子详情（p1、p2）", markdown)
        self.assertIn("| 帖子详情页 | 详情页 | 含点赞区 |", markdown)
        self.assertIn("### R-001 点赞　`SUSPECT_BUG`", markdown)
        self.assertIn("- 标注原因：点帖子正文跳个人主页", markdown)
        self.assertIn("| <点赞按钮> | 点击 | 点赞数 +1 | inline |", markdown)
        self.assertIn("- 规则：已点赞再次点击为取消", markdown)
        self.assertIn("## 页面摘要", markdown)
        self.assertIn("## 待澄清疑点汇总", markdown)
        self.assertIn("3 页写暂未开发", markdown)
        self.assertNotIn("待澄清疑点汇总", clean_prd_to_markdown(clean))


class PrdStoreReadTests(unittest.TestCase):
    def test_read_clean_prd_and_issues(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PrdStore(directory)
            job_id = "prd_" + "a" * 32
            self.assertIsNone(store.read_clean_prd(job_id))
            self.assertIsNone(store.read_issues(job_id))
            store.write_text(store.clean_prd_path(job_id), json.dumps(_clean_prd_payload(), ensure_ascii=False))
            store.write_text(store.issues_path(job_id), "## 疑点\n- 页码冲突")
            clean = store.read_clean_prd(job_id)
            self.assertEqual(clean.title, "社区 App PRD")
            self.assertEqual(store.read_issues(job_id).strip(), "## 疑点\n- 页码冲突")


class ParsePrdCommandTests(unittest.TestCase):
    def test_parse_prd_writes_prd_job_command(self):
        with tempfile.TemporaryDirectory() as directory:
            prd_store = PrdStore(directory)
            document_store = DocumentStore(directory)
            metadata = document_store.save_document("prd.pdf", b"%PDF-1.4")
            job_id = "prd_" + "d" * 32
            manifest = PageManifest(
                job_id=job_id,
                created_at="2026-01-01T00:00:00+00:00",
                document={"filename": "prd.pdf", "size": 10, "cache_key": "c" * 32},
                page_count=2,
                kept_count=2,
                dropped_count=0,
                pages=[
                    {"page_no": 1, "image_path": "a.png", "text_path": "a.txt", "chars": 10},
                    {"page_no": 2, "image_path": "b.png", "text_path": "b.txt", "chars": 10},
                ],
            )
            prd_store.save_manifest(manifest)
            runtime = SimpleNamespace(state={"active_document": metadata})
            with (
                patch.object(prd_tools, "prd_store", prd_store),
                patch.object(prd_tools, "document_store", document_store),
                patch.object(prd_tools, "prepare_job", new=AsyncMock(return_value=(manifest, False))),
            ):
                result = asyncio.run(
                    parse_prd.coroutine(tool_call_id="call_prd", runtime=runtime, document_id=metadata["document_id"])
                )
            self.assertIsInstance(result, Command)
            self.assertEqual(result.update["prd_job"]["job_id"], job_id)
            self.assertEqual(
                result.update["prd_job"]["clean_prd_path"],
                str(prd_store.clean_prd_path(job_id)),
            )
            message = result.update["messages"][0]
            self.assertEqual(message.tool_call_id, "call_prd")
            self.assertIn("prd.pdf", message.content)

    def test_parse_prd_failure_still_returns_string(self):
        runtime = SimpleNamespace(state={"active_document": None})
        result = asyncio.run(parse_prd.coroutine(tool_call_id="call_x", runtime=runtime))
        self.assertIsInstance(result, str)
        self.assertIn("没有附加 PRD", result)


class PrdJobRoutesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.prd_store = PrdStore(self.temporary.name)
        self.store = DocumentStore(self.temporary.name)
        self.job_id = "prd_" + "e" * 32
        self.prd_store.write_text(
            self.prd_store.clean_prd_path(self.job_id),
            json.dumps(_clean_prd_payload() | {"source": {"job_id": self.job_id, "filename": "prd.pdf", "page_count": 3, "kept_count": 2, "audit_model": "m"}}, ensure_ascii=False),
        )
        self.prd_store.write_text(self.prd_store.issues_path(self.job_id), "## 冲突\n- 页码不一致")
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.temporary.cleanup()

    def _request(self, path: str, method: str = "GET"):
        with (
            patch("case_agent.api.prd_store", self.prd_store),
            patch("case_agent.api.store", self.store),
        ):
            return getattr(self.client, method.lower())(path)

    def test_clean_prd_json_markdown_and_download(self):
        json_response = self._request(f"/prd-jobs/{self.job_id}/clean-prd")
        self.assertEqual(json_response.status_code, 200)
        self.assertEqual(json_response.json()["title"], "社区 App PRD")

        md_response = self._request(f"/prd-jobs/{self.job_id}/clean-prd?format=md")
        self.assertEqual(md_response.status_code, 200)
        self.assertIn("### R-001 点赞", md_response.text)
        self.assertIn("## 待澄清疑点汇总", md_response.text)

        download = self._request(f"/prd-jobs/{self.job_id}/clean-prd?format=md&download=1")
        self.assertIn("attachment", download.headers["content-disposition"])

        invalid = self._request(f"/prd-jobs/{self.job_id}/clean-prd?format=xml")
        self.assertEqual(invalid.status_code, 400)

    def test_issues_route(self):
        response = self._request(f"/prd-jobs/{self.job_id}/issues")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["job_id"], self.job_id)
        self.assertEqual(body["markdown"].strip(), "## 冲突\n- 页码不一致")
        download = self._request(f"/prd-jobs/{self.job_id}/issues?download=1")
        self.assertIn("text/markdown", download.headers["content-type"])
        self.assertIn("attachment", download.headers["content-disposition"])

    def test_promote_to_document_creates_upload_compatible_document(self):
        response = self._request(f"/prd-jobs/{self.job_id}/promote-to-document", "post")
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["filename"], "prd_cleaned.md")
        _, content = self.store.read_source(body["document_id"])
        text = content.decode("utf-8")
        self.assertIn("## 待澄清疑点汇总", text)
        self.assertIn("- 页码不一致", text)

    def test_missing_or_invalid_job_returns_404(self):
        missing = self._request("/prd-jobs/prd_" + "f" * 32 + "/issues")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "not_found")
        traversal = self._request("/prd-jobs/..%2F..%2Fetc/issues")
        self.assertIn(traversal.status_code, {400, 404})


class PictureDescriptionSwitchTests(unittest.TestCase):
    def test_picture_description_can_be_disabled_by_env(self):
        async def run():
            request_bodies = []

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/convert/file/async":
                    request_bodies.append(request.content.decode("utf-8"))
                    return httpx.Response(200, json={"task_id": "t", "task_status": "started"})
                if request.url.path == "/v1/status/poll/t":
                    return httpx.Response(200, json={"task_status": "success"})
                if request.url.path == "/v1/result/t":
                    return httpx.Response(
                        200,
                        json={
                            "status": "success",
                            "document": {
                                "md_content": "# 旅行\n正文",
                                "json_content": {"pictures": [{"prov": [{"page_no": 3}], "meta": {"description": {"text": "被跳过的描述"}}}]},
                            },
                        },
                    )
                return httpx.Response(404)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                parser = DocumentParser("http://docling.local", client=client, poll_interval=0)
                parsed = await parser.convert("旅行.pdf", b"%PDF-1.4")
            return parsed, request_bodies[0], parser

        with patch.dict(os.environ, {"DOCLING_DO_PICTURE_DESCRIPTION": "false"}):
            parsed, body, parser = asyncio.run(run())
        self.assertNotIn("被跳过的描述", parsed.markdown)
        self.assertRegex(body, r'name="do_picture_description"\r?\n\r?\nfalse')
        self.assertIn(f'name="picture_description_preset"\r\n\r\n{parser.picture_description_preset}', body)
        # 未显式配置预设时默认使用中性名称 default
        with patch.dict(os.environ, {"DOCLING_DO_PICTURE_DESCRIPTION": "false"}):
            os.environ.pop("DOCLING_PICTURE_DESCRIPTION_PRESET", None)
            default_parser = DocumentParser("http://docling.local")
            self.assertEqual(default_parser.picture_description_preset, "default")
        enabled_key = parser.cache_key("a.pdf", b"1")
        parser.do_picture_description = True
        self.assertNotEqual(parser.cache_key("a.pdf", b"1"), enabled_key)


class ConcurrentInvoke:
    """Returns overlapping points per segment in shuffled completion order."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, schema, messages):
        self.calls += 1
        if schema is Analysis:
            payload = json.loads(messages[1][1])
            segment = payload["segment"]
            await asyncio.sleep(0.05 if segment == 1 else 0.01)
            overlap = {
                "title": "失败锁定",
                "business_rule": "连续五次密码错误后锁定账户 30 分钟",
                "scenario": "验证连续失败后的账户状态",
                "source_ids": [1],
            }
            punctuation_dup = {**overlap, "business_rule": "连续五次密码错误后，锁定账户 30 分钟。", "scenario": "验证连续失败后的 账户状态"}
            unique = {
                "title": f"段落 {segment} 独有",
                "business_rule": f"规则 {segment}",
                "scenario": f"场景 {segment}",
                "source_ids": [1],
            }
            points = [overlap, unique] if segment == 1 else [punctuation_dup, unique]
            return Analysis.model_validate({"points": points, "open_questions": [f"问题 {segment}"]})
        payload = json.loads(messages[1][1])
        return CaseBatch.model_validate(
            {
                "cases": [
                    {
                        "point_id": point["id"],
                        "title": f"验证{point['title']}",
                        "priority": "P1",
                        "category": "negative",
                        "preconditions": ["测试账户可用"],
                        "test_data": ["错误密码"],
                        "steps": [{"action": "执行", "expected_result": "符合规则"}],
                        "assumptions": [],
                    }
                    for point in payload["points"]
                ]
            }
        )


class ConcurrencyTests(unittest.TestCase):
    def test_dedup_key_ignores_whitespace_and_punctuation(self):
        self.assertEqual(dedup_key("A，B。", "x y"), dedup_key("a b", "x,y"))

    def test_concurrent_chunks_merge_in_order_and_dedup(self):
        long_source = "\n".join(f"第 {index} 条需求" for index in range(1500))
        events = []

        async def progress(event):
            events.append(event)

        with patch("case_agent.services.generator.CASE_POINT_BATCH_SIZE", 1):
            suite = asyncio.run(
                generate_suite(
                    ParsedDocument(filename="登录需求.md", markdown=long_source),
                    make_metadata(),
                    suite_id="suite_" + "b" * 32,
                    model_id="deepseek-chat",
                    invoke=ConcurrentInvoke(),
                    progress=progress,
                    concurrency=2,
                )
            )
        self.assertEqual([point.id for point in suite.points], ["TP-001", "TP-002", "TP-003", "TP-004"])
        self.assertEqual([point.title for point in suite.points][:2], ["失败锁定", "段落 1 独有"])
        self.assertEqual([case.id for case in suite.cases], ["TC-001", "TC-002", "TC-003", "TC-004"])
        self.assertEqual([case.point_id for case in suite.cases], [point.id for point in suite.points])
        # 进度单调递增，且最终事件为 generating done
        currents = [event["current"] for event in events if event["stage"] == "analyzing" and event["status"] == "running"]
        self.assertEqual(currents, sorted(currents))
        self.assertEqual(events[-1]["stage"], "generating")
        self.assertEqual(events[-1]["status"], "done")
        self.assertEqual(events[-1]["case_count"], 4)
        self.assertGreaterEqual(CASE_POINT_BATCH_SIZE, 1)


class SupplementTests(unittest.TestCase):
    def test_supplement_for_target_points_extends_cases_only(self):
        base = make_suite()
        second_point = base.points[0].model_copy(update={"id": "TP-002", "title": "锁定期登录"})
        base = base.model_copy(update={"points": [base.points[0], second_point]})

        class Invoke:
            async def __call__(self, schema, messages):
                self.schema = schema
                self.payload = json.loads(messages[1][1])
                if schema is Analysis:
                    raise AssertionError("target_point_ids 模式不应再跑分析阶段")
                return CaseBatch.model_validate(
                    {
                        "cases": [
                            {
                                "point_id": self.payload["points"][0]["id"],
                                "title": "补充边界用例",
                                "priority": "P2",
                                "category": "boundary",
                                "preconditions": ["测试账户可用"],
                                "test_data": ["错误密码"],
                                "steps": [{"action": "执行", "expected_result": "符合规则"}],
                                "assumptions": [],
                            }
                        ]
                    }
                )

        invoke = Invoke()
        suite = asyncio.run(
            supplement_suite(
                base,
                parsed_document=ParsedDocument(filename="登录需求.md", markdown=SOURCE),
                target_point_ids=["TP-002", "TP-999"],
                suite_id="suite_" + "c" * 32,
                model_id="deepseek-chat",
                invoke=invoke,
                skill_guidance=None,
            )
        )
        self.assertEqual([point["id"] for point in invoke.payload["points"]], ["TP-002"])
        self.assertEqual(len(suite.points), 2)
        self.assertEqual([case.id for case in suite.cases], ["TC-001", "TC-002"])
        self.assertEqual(suite.cases[1].point_id, "TP-002")
        self.assertEqual(suite.cases[1].category, "boundary")
        self.assertNotEqual(suite.suite_id, base.suite_id)

    def test_supplement_with_focus_adds_points_and_merges_skills(self):
        base = make_suite()
        guidance = SimpleNamespace(applied_skills=["qa-mobile-app"], analysis_rules="", case_rules="", display_names={})

        class Invoke:
            async def __call__(self, schema, messages):
                if schema is Analysis:
                    return Analysis.model_validate(
                        {"points": [{"title": "找回密码", "business_rule": "锁定期间可找回密码", "scenario": "锁定期间点击找回", "source_ids": [1]}], "open_questions": []}
                    )
                payload = json.loads(messages[1][1])
                return CaseBatch.model_validate(
                    {
                        "cases": [
                            {
                                "point_id": point["id"],
                                "title": "验证找回",
                                "priority": "P2",
                                "category": "boundary",
                                "preconditions": ["测试账户可用"],
                                "test_data": ["错误密码"],
                                "steps": [{"action": "执行", "expected_result": "符合规则"}],
                                "assumptions": [],
                            }
                            for point in payload["points"]
                        ]
                    }
                )

        suite = asyncio.run(
            supplement_suite(
                base,
                parsed_document=ParsedDocument(filename="登录需求.md", markdown=SOURCE),
                focus="锁定期间的异常流程",
                suite_id="suite_" + "c" * 32,
                model_id="deepseek-chat",
                invoke=Invoke(),
                skill_guidance=guidance,
            )
        )
        self.assertEqual([point.id for point in suite.points], ["TP-001", "TP-002"])
        self.assertEqual([case.id for case in suite.cases], ["TC-001", "TC-002"])
        self.assertEqual(suite.applied_skills, ["qa-mobile-app"])

    def test_supplement_requires_targets_or_focus(self):
        from case_agent.errors import CaseAgentError

        with self.assertRaises(CaseAgentError):
            asyncio.run(
                supplement_suite(
                    make_suite(),
                    parsed_document=ParsedDocument(filename="x.md", markdown=SOURCE),
                    suite_id="suite_" + "c" * 32,
                    model_id="deepseek-chat",
                    invoke=lambda *args: None,
                )
            )


class ArtifactAuditSummaryTests(unittest.TestCase):
    def test_generate_and_supplement_artifacts_carry_audit_summary(self):
        for tool, generator_name in ((generate_test_cases, "generate_suite"), (supplement_test_cases, "supplement_suite")):
            with self.subTest(tool=tool.name), tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                save_cache = getattr(store, "save_parsed_markdown")
                save_cache(metadata["document_id"], "# 登录需求", DocumentParser().cache_key(metadata["filename"], "# 登录需求".encode()))
                suite = make_suite(metadata["document_id"])
                runtime = SimpleNamespace(
                    state={
                        "active_document": metadata,
                        "messages": [
                            ToolMessage(
                                content="已生成",
                                tool_call_id="call_prev",
                                name="generate_test_cases",
                                artifact={"type": "test_case_suite", "suite_id": suite.suite_id},
                            )
                        ],
                    }
                )
                store.save_suite(suite)
                events = []
                with (
                    patch("case_agent.tools.store", store),
                    patch("case_agent.tools.get_stream_writer", return_value=events.append),
                    patch(f"case_agent.tools.{generator_name}", new=AsyncMock(return_value=suite.model_copy(update={"suite_id": "suite_" + "9" * 32}))),
                ):
                    content, artifact = asyncio.run(
                        tool.coroutine(tool_call_id="call_a", runtime=runtime, locale="zh")
                    )
                self.assertIsNotNone(artifact, content)
                self.assertEqual(artifact["type"], "test_case_suite")
                summary = artifact["audit_summary"]
                self.assertEqual(
                    sorted(summary),
                    ["duplicate_pair_count", "positive_only_count", "priority_status", "quality_score", "vague_expectation_case_count"],
                )
                self.assertIn("质量分", content)


class SkillDetailRouteTests(unittest.TestCase):
    def test_get_skill_detail_route(self):
        client = TestClient(app)
        try:
            response = client.get("/skills/qa-defect-patterns")
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertEqual(body["name"], "qa-defect-patterns")
            self.assertIn("include_tools", body["metadata"])
            self.assertTrue(body["content"])
            self.assertIn("escaped-bugs.md", [item["name"] for item in body["references"]])
            self.assertEqual(client.get("/skills/not-a-skill").status_code, 404)
            self.assertEqual(client.get("/skills/..%2F..%2Fetc").status_code, 404)
        finally:
            client.close()
        self.assertIsNone(get_skill_detail("../../etc/passwd"))


class ExporterLabelTests(unittest.TestCase):
    def test_xlsx_and_markdown_use_chinese_category_labels(self):
        suite = make_suite().model_copy(update={"applied_skills": ["qa-test-design-core"]})
        workbook = load_workbook(io.BytesIO(suite_to_xlsx(suite)))
        sheet = workbook["测试用例"]
        header = [cell.value for cell in sheet[1]]
        self.assertEqual(sheet.cell(row=2, column=header.index("类型") + 1).value, "反向")
        self.assertEqual(CATEGORY_LABELS["state_transition"], "状态转换")
        markdown = suite_to_markdown(suite)
        self.assertIn("- 类型：反向", markdown)
        self.assertIn("- 生效技能：qa-test-design-core", markdown)
        self.assertEqual(re.search(r"^# .*? - 测试用例$", markdown, re.M).group(0), "# 登录需求.md - 测试用例")


class LargeDocumentTests(unittest.TestCase):
    """大文档不再被 9.6 万字符硬上限拦截，改为分块生成 + 问答检索。"""

    def test_limits_are_relaxed_for_chunked_generation(self):
        self.assertEqual(MAX_DOCUMENT_CHARS, 400_000)
        self.assertEqual(MAX_TEST_POINTS, 400)

    def test_split_document_chunks_documents_beyond_legacy_limit(self):
        markdown = "".join(f"第 {index} 条业务规则：连续失败 {index} 次后锁定账户。\n" for index in range(4_000))
        self.assertGreater(len(markdown), 96_000)
        chunks = split_document(markdown)
        self.assertGreater(len(chunks), 15)
        self.assertTrue(all(chunk.strip() for chunk in chunks))
        self.assertIn("第 1 条业务规则", chunks[0])
        self.assertIn(f"第 {4_000 - 1} 条业务规则", chunks[-1])

    def test_split_document_still_rejects_documents_above_new_limit(self):
        with self.assertRaises(CaseAgentError) as caught:
            split_document("中" * (MAX_DOCUMENT_CHARS + 1))
        self.assertEqual(caught.exception.code, "document_too_large")
        self.assertIn("400,000", caught.exception.message)

    def test_select_qa_segments_passes_small_documents_through(self):
        context, used, total = select_qa_segments("# 登录需求\n锁定 30 分钟。", "锁定多久？")
        self.assertEqual((context, used, total), ("# 登录需求\n锁定 30 分钟。", 1, 1))

    def test_select_qa_segments_keeps_relevant_segments_in_document_order(self):
        filler = "".join(f"无关段落 {index}：借款人信息展示与字段校验。\n" for index in range(3_000))
        markdown = filler + "黑名单管理：命中黑名单的申请直接拒绝。\n" + filler
        self.assertGreater(len(markdown), QA_CONTEXT_CHARS)
        context, used, total = select_qa_segments(markdown, "黑名单管理的拒绝规则是什么？")
        self.assertGreater(total, 10)
        self.assertGreaterEqual(used, 1)
        self.assertLessEqual(len(context), QA_CONTEXT_CHARS * 1.2)
        self.assertIn("命中黑名单的申请直接拒绝", context)
        indexes = [int(item) for item in re.findall(r"【片段 (\d+)/", context)]
        self.assertEqual(indexes, sorted(indexes))

    def test_answer_question_sends_bounded_context_for_large_documents(self):
        captured: dict[str, str] = {}

        class FakeModel:
            def __init__(self, **kwargs):
                captured["init"] = json.dumps(kwargs, ensure_ascii=False, default=str)

            async def ainvoke(self, messages, config=None):
                captured["human"] = messages[-1][1]
                return SimpleNamespace(content="命中黑名单的申请直接拒绝。", response_metadata={})

        filler = "".join(f"无关段落 {index}：借款人信息展示。\n" for index in range(6_000))
        markdown = filler + "黑名单管理：命中黑名单的申请直接拒绝。\n" + filler
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}),
            patch("case_agent.services.generator.ChatDeepSeek", new=FakeModel),
        ):
            answer = asyncio.run(
                answer_question(
                    ParsedDocument(filename="贷款需求.md", markdown=markdown),
                    "黑名单管理的拒绝规则是什么？",
                    model_id="deepseek-chat",
                )
            )
        self.assertEqual(answer, "命中黑名单的申请直接拒绝。")
        payload = json.loads(captured["human"])
        self.assertIn("document_scope", payload)
        self.assertIn("命中黑名单的申请直接拒绝", payload["document"])
        self.assertLess(len(payload["document"]), len(markdown) / 2)
