"""Unit tests for the PRD cleaning pipeline (stage 1 + contracts)."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command

from prd_cleaner.errors import PrdCleanError
from prd_cleaner.middleware import PageCardSinkMiddleware, PageImageMiddleware
from prd_cleaner.schemas import PageCard
from prd_cleaner.services.docling import DoclingPageClient, decode_data_uri, parse_result
from prd_cleaner.services.pipeline import prepare_job
from prd_cleaner.services.sanitize import (
    Block,
    PageBundle,
    collect_pages,
    detect_watermarks,
    find_catalog_pages,
    page_drop_reason,
    significant_chars,
    strip_watermarks,
)
from prd_cleaner.services.storage import PrdStore
from prd_cleaner import tools as prd_tools


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AH8l9HRiQAAAABJRU5ErkJggg=="
)
PNG_URI = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")
WATERMARK = "内部资料 请勿外传"


def build_docling_json(page_defs: list[dict]) -> dict:
    """Tiny DoclingDocument-shaped payload with body order, texts, tables, pictures."""
    texts: list[dict] = []
    pictures: list[dict] = []
    tables: list[dict] = []
    pages: dict[str, dict] = {}
    children: list[dict] = []
    for definition in page_defs:
        page_no = definition["page_no"]
        pages[str(page_no)] = {
            "size": {"width": 595.0, "height": 842.0},
            "image": {"uri": PNG_URI, "mimetype": "image/png"},
        }
        for label, text in definition.get("texts", []):
            index = len(texts)
            texts.append(
                {
                    "self_ref": f"#/texts/{index}",
                    "label": label,
                    "text": text,
                    "prov": [{"page_no": page_no}],
                }
            )
            children.append({"$ref": f"#/texts/{index}"})
        for rows in definition.get("tables", []):
            index = len(tables)
            cells = [
                {
                    "text": cell,
                    "start_row_offset_idx": row_index,
                    "start_col_offset_idx": column_index,
                    "end_row_offset_idx": row_index + 1,
                    "end_col_offset_idx": column_index + 1,
                }
                for row_index, row in enumerate(rows)
                for column_index, cell in enumerate(row)
            ]
            tables.append(
                {
                    "self_ref": f"#/tables/{index}",
                    "label": "table",
                    "prov": [{"page_no": page_no}],
                    "data": {"table_cells": cells},
                }
            )
            children.append({"$ref": f"#/tables/{index}"})
        for _ in range(definition.get("pictures", 0)):
            index = len(pictures)
            pictures.append(
                {
                    "self_ref": f"#/pictures/{index}",
                    "label": "picture",
                    "prov": [{"page_no": page_no}],
                }
            )
            children.append({"$ref": f"#/pictures/{index}"})
    return {
        "schema_name": "DoclingDocument",
        "version": "1.0.0",
        "body": {"self_ref": "#/body", "children": children},
        "texts": texts,
        "tables": tables,
        "pictures": pictures,
        "pages": pages,
    }


def sample_pages() -> list[dict]:
    return [
        {"page_no": 1, "texts": [("title", "APP产品需求文档")]},
        {
            "page_no": 2,
            "texts": [
                ("section_header", "目录"),
                ("text", "第一部分 产品结构图 ....... 3"),
                ("text", WATERMARK),
            ],
        },
        {
            "page_no": 3,
            "texts": [
                ("section_header", "2.1 帖子详情"),
                ("text", f"{WATERMARK}\n帖子正文\n点赞数 30\n点帖子正文跳个人主页"),
            ],
        },
        {
            "page_no": 4,
            "texts": [("text", f"{WATERMARK}\n评论区暂无内容")],
        },
        {
            "page_no": 5,
            "pictures": 1,
            "texts": [("text", WATERMARK)],
        },
        {"page_no": 6, "tables": [["", "", ""], ["", "", ""]]},
    ]


class SanitizeTests(unittest.TestCase):
    def test_blocks_are_ordered_and_grouped_by_page(self):
        pages = collect_pages(build_docling_json(sample_pages()), 6)
        self.assertEqual(sorted(pages), [1, 2, 3, 4, 5, 6])
        self.assertIn("2.1 帖子详情", pages[3].text())
        self.assertEqual(pages[6].blocks, [])
        self.assertEqual(pages[6].text(), "")

    def test_watermark_is_detected_and_stripped(self):
        pages = collect_pages(build_docling_json(sample_pages()), 6)
        hits = detect_watermarks(pages)
        self.assertTrue(any("请勿外传" in hit.text for hit in hits), hits)
        strip_watermarks(pages, hits)
        for page_no in (3, 4):
            self.assertNotIn("请勿外传", pages[page_no].text())
            self.assertNotIn("内部资料", pages[page_no].text())
        # 正文必须留下
        self.assertIn("点赞数 30", pages[3].text())
        # 只剩水印的页被清空
        self.assertEqual(pages[5].text(), "")

    def test_extra_watermark_pattern_from_env(self):
        pages = collect_pages(build_docling_json(sample_pages()), 6)
        with patch.dict("os.environ", {"PRD_WATERMARK_PATTERNS": "点赞数"}):
            strip_watermarks(pages, [])
        self.assertNotIn("点赞数", pages[3].text())

    def test_blank_page_rules(self):
        self.assertEqual(page_drop_reason(PageBundle(page_no=1)), "no_text")
        cover = PageBundle(
            page_no=1,
            blocks=[
                Block(kind="text", text="APP产品需求文档", page_no=1, label="title"),
                Block(kind="table", text="", page_no=1, label="table"),
            ],
        )
        self.assertEqual(page_drop_reason(cover), "cover_or_template")  # 封面：只有标题和空格子
        sparse = PageBundle(
            page_no=2, blocks=[Block(kind="text", text="评论区暂无内容", page_no=2, label="text")]
        )
        self.assertIsNone(page_drop_reason(sparse))  # 真实文案必须保留
        self.assertIsNone(page_drop_reason(PageBundle(page_no=3, pictures=1)))  # 纯图页保留
        self.assertEqual(significant_chars("a中点1"), 4)

    def test_catalog_page_is_recognized(self):
        pages = collect_pages(build_docling_json(sample_pages()), 6)
        self.assertIn(2, find_catalog_pages(pages))


class DoclingRequestTests(unittest.TestCase):
    def test_form_disables_picture_description_and_exports_page_images(self):
        client = DoclingPageClient(base_url="http://127.0.0.1:5001", api_key="k")
        form = dict(client.build_form("prd.pdf", b"%PDF-1.4"))
        self.assertEqual(form["do_picture_description"], (None, "false"))
        self.assertEqual(form["include_page_images"], (None, "true"))
        self.assertEqual(form["image_export_mode"], (None, "embedded"))
        self.assertEqual(form["images_scale"], (None, "2"))
        self.assertEqual(form["to_formats"], (None, "json"))
        # to_formats 只出现一次，避免服务端把 md 也塞回来
        names = [item[0] for item in client.build_form("prd.pdf", b"%PDF-1.4")]
        self.assertEqual(names.count("to_formats"), 1)
        self.assertIn("files", form)

    def test_images_scale_is_capped_at_server_limit(self):
        client = DoclingPageClient(base_url="http://127.0.0.1:5001", api_key="k", images_scale=4.0)
        self.assertEqual(client.images_scale, 2.0)

    def test_parse_result_decodes_page_images(self):
        json_content = build_docling_json(sample_pages())
        result = parse_result({"status": "success", "document": {"json_content": json_content}})
        self.assertEqual(result.page_count, 6)
        self.assertEqual(sorted(result.page_images), [1, 2, 3, 4, 5, 6])
        self.assertEqual(result.page_images[1], PNG)

    def test_missing_page_images_is_an_error(self):
        json_content = build_docling_json(sample_pages())
        for page in json_content["pages"].values():
            page.pop("image")
        with self.assertRaises(PrdCleanError) as ctx:
            parse_result({"status": "success", "document": {"json_content": json_content}})
        self.assertEqual(ctx.exception.code, "docling_no_page_images")

    def test_decode_data_uri_rejects_junk(self):
        self.assertIsNone(decode_data_uri("https://example.com/a.png"))
        self.assertIsNone(decode_data_uri("data:image/png,notbase64"))


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PrdStore(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _client(self) -> DoclingPageClient:
        json_content = build_docling_json(sample_pages())

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/convert/file/async"):
                return httpx.Response(200, json={"task_id": "t1", "task_status": "pending"})
            if request.url.path.endswith("/status/poll/t1"):
                return httpx.Response(200, json={"task_status": "success"})
            if request.url.path.endswith("/result/t1"):
                return httpx.Response(
                    200,
                    json={"status": "success", "document": {"json_content": json_content}},
                )
            return httpx.Response(404, json={})

        transport = httpx.MockTransport(handler)
        async_client = httpx.AsyncClient(transport=transport, trust_env=False)
        self.addAsyncCleanup(async_client.aclose)
        return DoclingPageClient(
            base_url="http://docling.test:5001",
            api_key="k",
            client=async_client,
            poll_interval=0,
        )

    async def test_prepare_job_writes_manifest_pages_and_cache(self):
        content = b"%PDF-1.4 fake"
        document = {"document_id": "doc_x"}
        manifest, reused = await prepare_job(
            store=self.store,
            filename="prd.pdf",
            content=content,
            document=document,
            client=self._client(),
        )
        self.assertFalse(reused)
        self.assertEqual(manifest.page_count, 6)
        self.assertEqual(manifest.kept_count, 4)  # p1 封面、p6 空白表格被丢弃
        self.assertEqual(manifest.dropped_count, 2)
        dropped = {page.page_no: page.drop_reason for page in manifest.pages if page.dropped}
        self.assertEqual(dropped, {1: "cover_or_template", 6: "no_text"})
        self.assertTrue(Path(manifest.catalog_path or "").is_file())

        for page in manifest.pages:
            if page.dropped:
                self.assertEqual(page.image_path, "")
                continue
            self.assertTrue(Path(page.image_path).is_file())
            self.assertTrue(Path(page.text_path).is_file())
            text = Path(page.text_path).read_text(encoding="utf-8")
            self.assertIn(f"PRD 第 {page.page_no} 页", text)
            self.assertNotIn("请勿外传", text)

        self.assertTrue(self.store.manifest_path(manifest.job_id).is_file())
        # 第二次调用命中缓存，不再请求 docling
        cached, reused_again = await prepare_job(
            store=self.store,
            filename="prd.pdf",
            content=content,
            document=document,
            client=DoclingPageClient(base_url="http://no-such-host:1", api_key="k"),
        )
        self.assertTrue(reused_again)
        self.assertEqual(cached.job_id, manifest.job_id)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PrdStore(self.temporary.name)
        self.job_id = "prd_" + "a" * 32

    def tearDown(self):
        self.temporary.cleanup()

    def test_card_round_trip_and_index(self):
        card = PageCard(
            page_no=3,
            page_kind="prototype",
            title="帖子详情",
            summary="展示帖子详情与评论区。",
            controls=[{"control": "<点赞按钮>", "action": "点击", "expected": "<点赞数> +1"}],
            anomalies=[{"kind": "suspect_bug", "detail": "点帖子正文跳个人主页"}],
        )
        path = self.store.save_card(self.job_id, card)
        self.assertTrue(path.is_file())
        self.assertEqual(self.store.read_card(self.job_id, 3).title, "帖子详情")

    def test_path_outside_store_is_rejected(self):
        with self.assertRaises(PrdCleanError):
            self.store.resolve_tool_path(r"C:\Windows\win.ini")

    def test_invalid_job_id_is_rejected(self):
        with self.assertRaises(PrdCleanError):
            self.store.job_dir("../../etc")


class MiddlewareTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PrdStore(self.temporary.name)
        self.job_id = "prd_" + "b" * 32

    def tearDown(self):
        self.temporary.cleanup()

    async def test_page_image_is_injected_into_human_message(self):
        image_path = self.store.page_image_path(self.job_id, 7)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(PNG)
        request = _FakeRequest(
            [HumanMessage(content=f"job_id: {self.job_id}\npage_no: 7\nimage_path: {image_path}")]
        )
        injected = PageImageMiddleware()._inject(request)
        blocks = injected.messages[0].content
        self.assertIsInstance(blocks, list)
        self.assertEqual(blocks[1]["type"], "image_url")
        self.assertTrue(blocks[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    async def test_missing_image_becomes_an_instruction_not_a_hallucination(self):
        request = _FakeRequest([HumanMessage(content="page_no: 7\nimage_path: C:/nope/x.png")])
        injected = PageImageMiddleware()._inject(request)
        text = injected.messages[0].content
        self.assertIn("整页图读取失败", text)
        self.assertIn("anomalies", text)

    async def test_card_is_written_and_receipt_replaces_payload(self):
        card = PageCard(
            page_no=2,
            page_kind="mindmap",
            title="产品结构",
            summary="产品结构脑图。",
        )
        message = ToolMessage(content=json.dumps(card.model_dump()), tool_call_id="call_1")
        tool_call = {
            "name": "task",
            "args": {
                "subagent_type": "page_extractor",
                "description": f"job_id: {self.job_id}\npage_no: 2\ntext_path: {self.store.page_text_path(self.job_id, 2)}",
            },
        }
        result = PageCardSinkMiddleware(store=self.store)._handle(tool_call, message)
        self.assertIsInstance(result, ToolMessage)
        self.assertIn("第 2 页完成", result.content)
        self.assertNotIn("产品结构脑图", result.content)
        self.assertTrue(self.store.page_card_path(self.job_id, 2).is_file())

    async def test_command_result_is_rewritten_too(self):
        card = PageCard(page_no=4, page_kind="text", title="评论区", summary="评论区说明。")
        inner = ToolMessage(content=json.dumps(card.model_dump()), tool_call_id="call_2")
        command = Command(update={"messages": [inner]})
        tool_call = {
            "name": "task",
            "args": {
                "subagent_type": "page_extractor",
                "description": f"page_no: 4\ntext_path: {self.store.page_text_path(self.job_id, 4)}",
            },
        }
        result = PageCardSinkMiddleware(store=self.store)._handle(tool_call, command)
        self.assertIsInstance(result, Command)
        self.assertIn("第 4 页完成", result.update["messages"][0].content)

    async def test_invalid_card_payload_is_parked_for_retry(self):
        message = ToolMessage(content="这不是 JSON", tool_call_id="call_3")
        tool_call = {
            "name": "task",
            "args": {
                "subagent_type": "page_extractor",
                "description": f"page_no: 5\ntext_path: {self.store.page_text_path(self.job_id, 5)}",
            },
        }
        result = PageCardSinkMiddleware(store=self.store)._handle(tool_call, message)
        self.assertIn("请重试该页", result.content)
        self.assertTrue((self.store.pages_dir(self.job_id) / "p0005.card.raw.txt").is_file())

    async def test_other_subagents_are_untouched(self):
        message = ToolMessage(content="x", tool_call_id="call_4")
        tool_call = {"name": "task", "args": {"subagent_type": "prd_auditor", "description": "hi"}}
        result = PageCardSinkMiddleware(store=self.store)._handle(tool_call, message)
        self.assertIs(result, message)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PrdStore(self.temporary.name)
        self.job_id = "prd_" + "c" * 32
        self.manifest_patch = patch.object(prd_tools, "prd_store", self.store)
        self.manifest_patch.start()
        from prd_cleaner.schemas import ManifestDocument, PageEntry, PageManifest

        manifest = PageManifest(
            job_id=self.job_id,
            created_at="2026-01-01T00:00:00+00:00",
            document=ManifestDocument(filename="prd.pdf", size=10, cache_key="c" * 32),
            page_count=2,
            kept_count=2,
            dropped_count=0,
            pages=[
                PageEntry(page_no=1, image_path="a.png", text_path="a.txt", chars=10),
                PageEntry(page_no=2, image_path="b.png", text_path="b.txt", chars=10),
            ],
        )
        self.store.save_manifest(manifest)

    def tearDown(self):
        self.manifest_patch.stop()
        self.temporary.cleanup()

    def test_save_clean_prd_validates_and_reports_tags(self):
        payload = {
            "title": "社区 App PRD",
            "sections": [{"title": "帖子详情", "level": 1, "page_nos": [1, 2]}],
            "glossary": [{"canonical": "帖子详情页", "aliases": ["详情页"]}],
            "items": [
                {
                    "id": "R-001",
                    "page_nos": [1],
                    "section": "帖子详情",
                    "title": "点赞",
                    "description": "点击 <点赞按钮> 后 <点赞数> +1。",
                    "tags": ["SUSPECT_BUG"],
                    "tag_reason": "点帖子正文跳个人主页",
                }
            ],
            "pages": [{"page_no": 1, "kind": "prototype", "title": "详情", "summary": "说明"}],
        }
        result = prd_tools.save_clean_prd.func(self.job_id, json.dumps(payload, ensure_ascii=False))
        self.assertIn("已保存 clean_prd.json", result)
        self.assertIn("SUSPECT_BUG 1", result)
        saved = json.loads(self.store.clean_prd_path(self.job_id).read_text(encoding="utf-8"))
        self.assertEqual(saved["source"]["job_id"], self.job_id)
        self.assertEqual(saved["items"][0]["tags"], ["SUSPECT_BUG"])

    def test_save_clean_prd_reports_schema_errors(self):
        result = prd_tools.save_clean_prd.func(self.job_id, json.dumps({"title": "x"}))
        self.assertIn("schema_invalid", result)

    def test_save_issues_writes_markdown(self):
        result = prd_tools.save_issues.func(self.job_id, "## 冲突\n- 3 页写暂未开发却有注释")
        self.assertIn("已保存 prd_issues.md", result)
        self.assertIn("暂未开发", self.store.issues_path(self.job_id).read_text(encoding="utf-8"))


class _FakeRequest:
    """Minimal stand-in for ModelRequest used by the image middleware."""

    def __init__(self, messages):
        self.messages = messages

    def override(self, **kwargs):
        return _FakeRequest(kwargs.get("messages", self.messages))


def _build_real_sample_pdf() -> bytes:
    """Build a tiny multi-page PDF with text-only and vector-diagram pages."""
    import pymupdf

    with pymupdf.open() as doc:
        # Page 1: pure text + repeated watermark
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Section 1 Login Specification", fontsize=16)
        p1.insert_text((72, 110), "Users enter phone number and verification code to sign in.", fontsize=11)
        p1.insert_text((72, 130), "Lock account for 30 minutes after five consecutive failures.", fontsize=11)
        p1.insert_text((72, 800), "CONFIDENTIAL WATERMARK", fontsize=9)

        # Page 2: vector diagram (diagonal arrows + curve) + repeated watermark
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Section 2 Prototype Flow", fontsize=16)
        p2.insert_text((72, 110), "Tap submit button to jump to confirmation page.", fontsize=11)
        shape = p2.new_shape()
        shape.draw_line(pymupdf.Point(100, 200), pymupdf.Point(250, 320))
        shape.draw_line(pymupdf.Point(250, 320), pymupdf.Point(340, 210))
        shape.draw_bezier(
            pymupdf.Point(100, 350),
            pymupdf.Point(160, 420),
            pymupdf.Point(240, 420),
            pymupdf.Point(300, 350),
        )
        shape.finish(color=(0, 0, 0), width=1.5)
        shape.commit()
        p2.insert_text((72, 800), "CONFIDENTIAL WATERMARK", fontsize=9)

        # Page 3: pure text + repeated watermark
        p3 = doc.new_page()
        p3.insert_text((72, 72), "Section 3 Error Codes", fontsize=16)
        p3.insert_text((72, 110), "Code 4001 indicates expired SMS token and requires resend.", fontsize=11)
        p3.insert_text((72, 800), "CONFIDENTIAL WATERMARK", fontsize=9)

        # Page 4: blank page (should be dropped without rendering image)
        doc.new_page()
        return doc.tobytes()


class LocalParserTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PrdStore(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    async def test_local_pdf_splitter_detects_visual_pages_strips_watermarks_and_outputs_jpeg(self):
        pdf_bytes = _build_real_sample_pdf()
        manifest, reused = await prepare_job(
            store=self.store,
            filename="sample.pdf",
            content=pdf_bytes,
            document={"document_id": "doc_local"},
        )
        self.assertFalse(reused)
        self.assertEqual(manifest.converter, "pymupdf")
        self.assertEqual(manifest.page_count, 4)
        self.assertEqual(manifest.kept_count, 3)
        self.assertEqual(manifest.dropped_count, 1)

        by_page = {p.page_no: p for p in manifest.pages}
        self.assertTrue(by_page[4].dropped)
        self.assertEqual(by_page[4].image_path, "")
        self.assertFalse(by_page[1].has_visual)
        self.assertTrue(by_page[2].has_visual)
        self.assertFalse(by_page[3].has_visual)

        # Images are compressed JPEG and watermarks stripped from extracted text.
        for pno in (1, 2, 3):
            img_path = Path(by_page[pno].image_path)
            self.assertEqual(img_path.suffix, ".jpg")
            self.assertTrue(img_path.read_bytes().startswith(b"\xff\xd8\xff"))
            txt = Path(by_page[pno].text_path).read_text(encoding="utf-8")
            self.assertNotIn("CONFIDENTIAL WATERMARK", txt)

        # Second call reuses cache immediately.
        cached, reused_again = await prepare_job(
            store=self.store,
            filename="sample.pdf",
            content=pdf_bytes,
            document={"document_id": "doc_local"},
        )
        self.assertTrue(reused_again)
        self.assertEqual(cached.job_id, manifest.job_id)

    async def test_local_markdown_splitter_produces_text_only_pages(self):
        md = "# 登录模块\n用户输入手机号登录。\n\n## 异常规则\n连续失败五次锁定 30 分钟。\n".encode("utf-8")
        manifest, reused = await prepare_job(
            store=self.store,
            filename="prd.md",
            content=md,
            document={"document_id": "doc_md"},
        )
        self.assertFalse(reused)
        self.assertEqual(manifest.converter, "local_text")
        self.assertEqual(manifest.kept_count, 1)
        self.assertFalse(manifest.pages[0].has_visual)
        self.assertEqual(manifest.pages[0].image_path, "")
        self.assertTrue(Path(manifest.pages[0].text_path).is_file())


class FastExtractorAndAuditorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = PrdStore(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    async def test_concurrent_extract_routes_text_and_vision_and_caches_cards(self):
        from types import SimpleNamespace
        from prd_cleaner.services.extractor import extract_pages

        pdf_bytes = _build_real_sample_pdf()
        manifest, _ = await prepare_job(
            store=self.store,
            filename="sample.pdf",
            content=pdf_bytes,
            document={"document_id": "doc_1"},
        )

        vision_calls: list[int] = []
        text_calls: list[int] = []

        class FakeVision:
            async def ainvoke(self, messages, config=None):
                human = messages[-1].content
                self.assert_list = isinstance(human, list)
                text_part = human[0]["text"]
                page_no = int([line for line in text_part.splitlines() if line.startswith("页号：")][0].split("：", 1)[1])
                vision_calls.append(page_no)
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "page_no": page_no,
                            "page_kind": "prototype",
                            "title": f"原型页 {page_no}",
                            "section_path": ["核心流程"],
                            "summary": "包含箭头跳转说明。",
                            "controls": [
                                {"control": "提交按钮", "action": "点击", "expected": "跳转确认页", "origin": "annotation"}
                            ],
                            "anomalies": [{"kind": "suspect_bug", "detail": "跳转目标与标题不一致", "where": "右上角"}],
                        },
                        ensure_ascii=False,
                    )
                )

        class FakeText:
            async def ainvoke(self, messages, config=None):
                text_part = str(messages[-1].content)
                page_no = int([line for line in text_part.splitlines() if line.startswith("页号：")][0].split("：", 1)[1])
                text_calls.append(page_no)
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "page_no": page_no,
                            "page_kind": "text",
                            "title": f"说明页 {page_no}",
                            "section_path": ["登录模块"],
                            "summary": "定义登录与错误码规则。",
                            "rules": ["连续失败 5 次锁定 30 分钟"],
                        },
                        ensure_ascii=False,
                    )
                )

        summary = await extract_pages(
            store=self.store,
            manifest=manifest,
            vision_model=FakeVision(),
            text_model=FakeText(),
            concurrency=4,
            text_fast_path=True,
        )
        self.assertEqual(summary.succeeded, 3)
        self.assertEqual(summary.failed_pages, [])
        self.assertEqual(sorted(vision_calls), [2])
        self.assertEqual(sorted(text_calls), [1, 3])
        self.assertEqual(summary.vision_count, 1)
        self.assertEqual(summary.text_count, 2)
        self.assertEqual(summary.cached_count, 0)

        # Second run reuses all 3 cards without invoking any model.
        class FailIfCalled:
            async def ainvoke(self, messages, config=None):
                raise AssertionError("cached cards should not invoke models")

        cached_summary = await extract_pages(
            store=self.store,
            manifest=manifest,
            vision_model=FailIfCalled(),
            text_model=FailIfCalled(),
            concurrency=4,
        )
        self.assertEqual(cached_summary.cached_count, 3)
        self.assertEqual(cached_summary.vision_count, 0)
        self.assertEqual(cached_summary.text_count, 0)

    async def test_audit_job_parallel_direct_and_deterministic_pages(self):
        from types import SimpleNamespace
        from prd_cleaner.services.auditor import audit_job

        pdf_bytes = _build_real_sample_pdf()
        manifest, _ = await prepare_job(
            store=self.store,
            filename="sample.pdf",
            content=pdf_bytes,
            document={"document_id": "doc_2"},
        )
        for pno in (1, 2, 3):
            self.store.save_card(
                manifest.job_id,
                PageCard(
                    page_no=pno,
                    page_kind="prototype" if pno == 2 else "text",
                    title=f"第 {pno} 页标题",
                    summary=f"第 {pno} 页功能说明。",
                    anomalies=[{"kind": "not_developed", "detail": "写着暂未开发却有按钮注释"}] if pno == 2 else [],
                ),
            )

        calls = 0

        class FakeAuditModel:
            def bind(self, **kwargs):
                return _Bound(kwargs)

            async def ainvoke(self, messages, config=None):
                nonlocal calls
                calls += 1
                return SimpleNamespace(content="## 1. 暂未开发\n- [p2] 写着暂未开发却有按钮注释")

        class _Bound:
            def __init__(self, kwargs):
                self.kwargs = kwargs

            async def ainvoke(self, messages, config=None):
                nonlocal calls
                calls += 1
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "title": "示例登录 PRD",
                            "sections": [{"title": "登录", "level": 1, "page_nos": [1, 2, 3], "children": []}],
                            "glossary": [{"canonical": "验证码", "aliases": ["短信码"], "note": "6位数字"}],
                            "items": [
                                {
                                    "id": "R-001",
                                    "page_nos": [1, 2],
                                    "section": "登录",
                                    "title": "手机号登录",
                                    "description": "输入手机号和验证码登录。",
                                    "tags": ["NOT_DEVELOPED"],
                                    "tag_reason": "p2 写暂未开发但给了注释",
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                )

        result = await audit_job(store=self.store, manifest=manifest, model=FakeAuditModel())
        self.assertEqual(calls, 2)  # parallel clean_prd + issues_md
        self.assertEqual(result.mode, "direct")
        self.assertEqual(len(result.clean_prd.pages), 3)  # deterministically built from cards
        self.assertEqual(result.tag_counts["NOT_DEVELOPED"], 1)
        self.assertTrue(result.clean_prd_path.is_file())
        self.assertTrue(result.issues_path.is_file())

    async def test_clean_prd_tool_streams_progress_and_reuses_full_cache(self):
        from types import SimpleNamespace
        from case_agent.services.storage import DocumentStore
        from prd_cleaner.services.auditor import AuditResult
        from prd_cleaner.services.extractor import ExtractionSummary
        from prd_cleaner.schemas import CleanPRD, CleanPRDSource

        doc_store = DocumentStore(self.temporary.name)
        meta = doc_store.save_document("sample.pdf", _build_real_sample_pdf())
        events: list[dict] = []

        async def fake_extract(*, store, manifest, force=False, progress=None, **kwargs):
            for p in manifest.pages:
                if not p.dropped:
                    store.save_card(
                        manifest.job_id,
                        PageCard(page_no=p.page_no, page_kind="text", title=f"P{p.page_no}", summary="ok"),
                    )
            if progress:
                await progress({"event": "start", "total": manifest.kept_count, "completed": 0, "cached_count": 0, "vision_planned": 1, "text_planned": 2, "concurrency": 6, "pages": []})
                await progress({"event": "page_done", "page_no": 1, "route": "text", "completed": 1, "total": manifest.kept_count, "vision_count": 0, "text_count": 1, "cached_count": 0, "failed_count": 0, "page_kind": "text", "title": "P1", "anomalies": 0, "elapsed_ms": 120})
            return ExtractionSummary(job_id=manifest.job_id, total_pages=manifest.kept_count, succeeded=manifest.kept_count, vision_count=1, text_count=2, elapsed_ms=300)

        async def fake_audit(*, store, manifest, failed_pages=None, focus="", progress=None, **kwargs):
            clean = CleanPRD(
                title="示例 PRD",
                source=CleanPRDSource(job_id=manifest.job_id, filename=manifest.document.filename, page_count=manifest.page_count, kept_count=manifest.kept_count, audit_model="deepseek-chat"),
                generated_at="2026-01-01T00:00:00+00:00",
                sections=[{"title": "登录", "level": 1, "page_nos": [1, 2, 3]}],
                items=[{"id": "R-001", "page_nos": [1], "section": "登录", "title": "登录", "description": "登录说明", "tags": ["SUSPECT_BUG"], "tag_reason": "测试"}],
                pages=[{"page_no": 1, "kind": "text", "title": "P1", "summary": "ok"}],
            )
            cpath = store.save_clean_prd(manifest.job_id, clean)
            ipath = store.save_issues(manifest.job_id, "## 疑点\n- [p1] 示例")
            return AuditResult(
                job_id=manifest.job_id,
                clean_prd=clean,
                clean_prd_path=cpath,
                issues_markdown="## 疑点\n- [p1] 示例",
                issues_path=ipath,
                tag_counts={"NOT_DEVELOPED": 0, "SUSPECT_BUG": 1, "ENTRY_ONLY": 0},
                elapsed_ms=200,
            )

        runtime = SimpleNamespace(state={"active_document": meta})
        with (
            patch.object(prd_tools, "prd_store", self.store),
            patch.object(prd_tools, "document_store", doc_store),
            patch.object(prd_tools, "get_stream_writer", return_value=events.append),
            patch.object(prd_tools, "extract_pages", side_effect=fake_extract),
            patch.object(prd_tools, "audit_job", side_effect=fake_audit),
        ):
            res1 = await prd_tools.clean_prd.coroutine(tool_call_id="call_clean_1", runtime=runtime)
            self.assertIsInstance(res1, Command)
            self.assertIn("prd_job", res1.update)
            msg1 = res1.update["messages"][0]
            self.assertEqual(msg1.artifact["type"], "prd_clean_result")
            self.assertEqual(msg1.artifact["item_count"], 1)
            self.assertTrue(any(e.get("type") == "prd_clean_progress" for e in events))
            self.assertTrue(any(e.get("type") == "activity_event" for e in events))

        # Second call with same doc and no focus hits full-pipeline cache without calling extract/audit.
        with (
            patch.object(prd_tools, "prd_store", self.store),
            patch.object(prd_tools, "document_store", doc_store),
            patch.object(prd_tools, "get_stream_writer", return_value=lambda _: None),
            patch.object(prd_tools, "extract_pages", side_effect=AssertionError("should reuse cache")),
            patch.object(prd_tools, "audit_job", side_effect=AssertionError("should reuse cache")),
        ):
            res2 = await prd_tools.clean_prd.coroutine(tool_call_id="call_clean_2", runtime=runtime)
            self.assertIsInstance(res2, Command)
            self.assertTrue(res2.update["messages"][0].artifact["reused_full_cache"])


if __name__ == "__main__":
    unittest.main()