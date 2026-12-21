import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from case_agent.errors import CaseAgentError
from case_agent.schemas import MAX_DOCUMENT_CHARS
from case_agent.services.parser import (
    DocumentParser,
    _merge_picture_descriptions,
    decode_text,
    validate_file,
)
from case_agent.services.storage import PARSED_CACHE_FILENAME, DocumentStore
from tests.factories import make_suite


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = DocumentStore(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_document_round_trip_and_suite_persistence(self):
        metadata = self.store.save_document("需求.md", "# 登录\n连续失败锁定".encode())
        document_id = metadata["document_id"]
        self.assertTrue(document_id.startswith("doc_"))
        loaded, content = self.store.read_source(document_id)
        self.assertEqual(loaded.filename, "需求.md")
        assert content is not None
        (self.store.documents_root / document_id / "parsed.md").write_text(
            "旧版缓存",
            encoding="utf-8",
        )
        self.assertIsNone(self.store.get_parsed_markdown(document_id))
        self.store.save_parsed_markdown(document_id, "# 登录\n连续失败锁定")
        self.assertIn("连续失败", self.store.get_parsed_markdown(document_id) or "")
        self.assertTrue(
            (self.store.documents_root / document_id / PARSED_CACHE_FILENAME).exists()
        )

        suite = make_suite()
        self.store.save_suite(suite)
        self.assertEqual(self.store.get_suite(suite.suite_id).cases[0].id, "TC-001")

    def test_shared_cache_is_scoped_to_content_and_parser_profile(self):
        content = "# 相同需求".encode()
        parser = DocumentParser()
        cache_key = parser.cache_key("需求.md", content)
        other_profile = parser.cache_key("需求.pdf", b"%PDF-1.4 test")
        self.store.save_shared_parsed_markdown(cache_key, "# 相同需求\n解析结果")
        self.assertEqual(
            self.store.get_shared_parsed_markdown(cache_key),
            "# 相同需求\n解析结果",
        )
        self.assertIsNone(self.store.get_shared_parsed_markdown(other_profile))

    def test_document_cache_rejects_a_different_parser_profile(self):
        metadata = self.store.save_document("需求.md", "# 登录".encode())
        _, content = self.store.read_source(metadata["document_id"])
        parser = DocumentParser()
        cache_key = parser.cache_key("需求.md", content)
        other_key = parser.cache_key("需求.pdf", b"%PDF-1.4 test")
        self.store.save_parsed_markdown(metadata["document_id"], "# 登录\n解析", cache_key)
        self.assertEqual(
            self.store.get_parsed_markdown(metadata["document_id"], cache_key),
            "# 登录\n解析",
        )
        self.assertIsNone(self.store.get_parsed_markdown(metadata["document_id"], other_key))

    def test_invalid_ids_are_rejected(self):
        with self.assertRaises(CaseAgentError) as caught:
            self.store.get_metadata("../metadata")
        self.assertEqual(caught.exception.code, "invalid_id")

    def test_missing_document_has_public_404(self):
        with self.assertRaises(CaseAgentError) as caught:
            self.store.get_metadata("doc_" + "0" * 32)
        self.assertEqual(caught.exception.status, 404)


class ParserTests(unittest.TestCase):
    def test_text_decoding_and_local_conversion(self):
        self.assertEqual(decode_text("中文需求".encode()), "中文需求")
        self.assertEqual(decode_text("中文需求".encode("utf-16")), "中文需求")
        parsed = asyncio.run(DocumentParser().convert("需求.md", "# 登录规则".encode()))
        self.assertEqual(parsed.markdown, "# 登录规则")

    def test_file_validation(self):
        with self.assertRaises(CaseAgentError) as caught:
            validate_file("需求.exe", b"content")
        self.assertEqual(caught.exception.code, "unsupported_format")
        with self.assertRaises(CaseAgentError):
            validate_file("需求.pdf", b"not-a-pdf")
        with self.assertRaises(CaseAgentError):
            validate_file("需求.md", b"")

    def test_docling_async_protocol(self):
        async def run():
            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/convert/file/async":
                    return httpx.Response(200, json={"task_id": "task-1", "task_status": "started"})
                if request.url.path == "/v1/status/poll/task-1":
                    return httpx.Response(200, json={"task_id": "task-1", "task_status": "success"})
                if request.url.path == "/v1/result/task-1":
                    return httpx.Response(
                        200,
                        json={"status": "success", "document": {"md_content": "# 登录需求"}},
                    )
                return httpx.Response(404)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                parser = DocumentParser(
                    "http://docling.local",
                    client=client,
                    poll_interval=0,
                )
                return await parser.convert("需求.pdf", b"%PDF-1.4 test")

        parsed = asyncio.run(run())
        self.assertEqual(parsed.markdown, "# 登录需求")

    def test_docling_multimodal_description_is_merged(self):
        async def run():
            request_bodies = []

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/convert/file/async":
                    request_bodies.append(request.content.decode("utf-8"))
                    return httpx.Response(200, json={"task_id": "task-2", "task_status": "started"})
                if request.url.path == "/v1/status/poll/task-2":
                    return httpx.Response(200, json={"task_id": "task-2", "task_status": "success"})
                if request.url.path == "/v1/result/task-2":
                    return httpx.Response(
                        200,
                        json={
                            "status": "success",
                            "document": {
                                "md_content": "# 旅行\n\n正文",
                                "json_content": {
                                    "pictures": [
                                        {
                                            "prov": [{"page_no": 3}],
                                            "meta": {
                                                "description": {
                                                    "text": "印度游学Vlog，地点包括菩提迦耶。"
                                                }
                                            },
                                        }
                                    ]
                                },
                            },
                        },
                    )
                return httpx.Response(404)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                parser = DocumentParser(
                    "http://docling.local",
                    client=client,
                    poll_interval=0,
                )
                events = []
                parsed = await parser.convert(
                    "旅行.pdf",
                    b"%PDF-1.4 test",
                    progress=events.append,
                )
            return parsed, request_bodies[0], events

        with patch.dict(
            os.environ,
            {
                "DOCLING_PICTURE_DESCRIPTION_PRESET": "travel_qwen_fast",
                "DOCLING_IMAGES_SCALE": "1.25",
            },
        ):
            parsed, body, events = asyncio.run(run())
        self.assertIn("## 第 3 页图片 1 的多模态描述", parsed.markdown)
        self.assertIn("印度游学Vlog，地点包括菩提迦耶。", parsed.markdown)
        self.assertEqual(body.count('name="to_formats"'), 2)
        self.assertIn('name="do_picture_description"', body)
        self.assertIn('name="force_ocr"', body)
        self.assertIn("rapidocr_zh", body)
        self.assertIn("travel_qwen_fast", body)
        self.assertIn('name="images_scale"', body)
        self.assertIn("1.25", body)
        self.assertIn("understanding", [event["stage"] for event in events])

    def test_existing_picture_description_is_not_duplicated(self):
        description = "印度游学Vlog，地点包括菩提迦耶。"
        markdown = f"# 旅行\n\n<!-- image -->\n\n{description}"
        result = _merge_picture_descriptions(
            markdown,
            {
                "pictures": [
                    {
                        "prov": [{"page_no": 3}],
                        "meta": {"description": {"text": description}},
                    }
                ]
            },
        )
        self.assertEqual(result.count(description), 1)

    def test_oversized_parsed_document_is_rejected(self):
        with self.assertRaises(CaseAgentError) as caught:
            asyncio.run(
                DocumentParser().convert("large.md", ("中" * (MAX_DOCUMENT_CHARS + 1)).encode())
            )
        self.assertEqual(caught.exception.code, "document_too_large")
        self.assertIn(f"{MAX_DOCUMENT_CHARS:,}", caught.exception.message)

    def test_large_parsed_document_beyond_legacy_limit_is_accepted(self):
        """9.6 万字符以上的文档不再直接拒绝，交给生成阶段分块处理。"""
        parsed = asyncio.run(DocumentParser().convert("large.md", ("中" * 120_000).encode()))
        self.assertEqual(len(parsed.markdown), 120_000)

    def test_local_xlsx_parsing_without_docling(self):
        import io
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "登录规则"
        ws.append(["字段", "约束"])
        ws.append(["手机号", "11 位数字"])
        ws.append(["验证码", "6 位数字，5 分钟有效"])
        buf = io.BytesIO()
        wb.save(buf)

        parser = DocumentParser("http://unreachable.invalid:1")
        parsed = asyncio.run(parser.convert("需求表.xlsx", buf.getvalue()))
        self.assertIn("## 工作表：登录规则", parsed.markdown)
        self.assertIn("| 手机号 | 11 位数字 |", parsed.markdown)
        self.assertIn("6 位数字，5 分钟有效", parsed.markdown)

    def test_local_docx_text_only_parsing_when_picture_description_disabled(self):
        import io
        import zipfile

        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>黑名单管理</w:t></w:r></w:p>'
            "<w:p><w:r><w:t>命中黑名单的借款申请直接拒绝。</w:t></w:r></w:p>"
            "<w:tbl>"
            "<w:tr><w:tc><w:p><w:r><w:t>字段</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>规则</w:t></w:r></w:p></w:tc></w:tr>"
            "<w:tr><w:tc><w:p><w:r><w:t>身份证号</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>必填</w:t></w:r></w:p></w:tc></w:tr>"
            "</w:tbl>"
            "</w:body></w:document>"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)

        with patch.dict(os.environ, {"DOCLING_DO_PICTURE_DESCRIPTION": "false"}):
            parser = DocumentParser("http://unreachable.invalid:1")
            parsed = asyncio.run(parser.convert("贷款需求.docx", buf.getvalue()))
        self.assertIn("# 黑名单管理", parsed.markdown)
        self.assertIn("命中黑名单的借款申请直接拒绝。", parsed.markdown)
        self.assertIn("| 身份证号 | 必填 |", parsed.markdown)

    def test_local_pdf_parsing_only_sends_visual_pages_to_vlm(self):
        import pymupdf
        from types import SimpleNamespace
        from case_agent.services.fast_parser import VisionDescriber

        with pymupdf.open() as doc:
            p1 = doc.new_page()
            p1.insert_text((72, 72), "Page 1 Pure Text Spec", fontsize=14)
            p1.insert_text((72, 110), "Pure text requirements with more than twenty valid characters here.", fontsize=11)
            p2 = doc.new_page()
            p2.insert_text((72, 72), "Page 2 Flow Diagram", fontsize=14)
            p2.insert_text((72, 110), "Visual workflow page description below.", fontsize=11)
            shape = p2.new_shape()
            shape.draw_line(pymupdf.Point(100, 180), pymupdf.Point(240, 290))
            shape.draw_bezier(
                pymupdf.Point(100, 300),
                pymupdf.Point(160, 360),
                pymupdf.Point(220, 360),
                pymupdf.Point(280, 300),
            )
            shape.finish(color=(0, 0, 0), width=1.5)
            shape.commit()
            pdf_bytes = doc.tobytes()

        described_prompts: list[str] = []

        class FakeVision:
            async def ainvoke(self, messages, config=None):
                described_prompts.append(messages[-1].content[0]["text"])
                return SimpleNamespace(content="- 点击提交按钮 -> 跳转审批通过页")

        events = []
        with patch.dict(os.environ, {"DOCLING_DO_PICTURE_DESCRIPTION": "true"}):
            parser = DocumentParser(
                "http://unreachable.invalid:1",
                vision_describer=VisionDescriber(injected_model=FakeVision()),
            )
            parsed = asyncio.run(parser.convert("流程.pdf", pdf_bytes, progress=events.append))

        self.assertEqual(len(described_prompts), 1)
        self.assertIn("第 2/2 页", described_prompts[0])
        self.assertIn("Pure text requirements", parsed.markdown)
        self.assertIn("点击提交按钮 -> 跳转审批通过页", parsed.markdown)
        self.assertIn("understanding", [e["stage"] for e in events])

    def test_local_single_image_uses_direct_vision_describer(self):
        import base64
        from types import SimpleNamespace
        from case_agent.services.fast_parser import VisionDescriber

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AH8l9HRiQAAAABJRU5ErkJggg=="
        )

        class FakeVision:
            async def ainvoke(self, messages, config=None):
                return SimpleNamespace(content="## 登录弹窗\n- 输入手机号与密码后点击登录")

        parser = DocumentParser(
            "http://unreachable.invalid:1",
            vision_describer=VisionDescriber(injected_model=FakeVision()),
        )
        parsed = asyncio.run(parser.convert("登录页.png", png))
        self.assertIn("登录弹窗", parsed.markdown)


if __name__ == "__main__":
    unittest.main()
