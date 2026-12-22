import asyncio
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from case_agent.agent import agent
from case_agent.errors import CaseAgentError
from case_agent.schemas import ParsedDocument
from case_agent.services.parser import DocumentParser
from case_agent.services.storage import DocumentStore
from case_agent.tools import (
    _load_parsed_document,
    _summary,
    answer_document_question,
    generate_test_cases,
)
from tests.factories import make_suite


def save_current_cache(store, metadata, markdown):
    _, content = store.read_source(metadata["document_id"])
    cache_key = DocumentParser().cache_key(metadata["filename"], content)
    store.save_parsed_markdown(metadata["document_id"], markdown, cache_key)


class AgentToolTests(unittest.TestCase):
    def test_agent_has_document_state_and_generation_tool(self):
        self.assertIn("active_document", agent.channels)
        tool_names = set(agent.nodes["tools"].bound._tools_by_name)
        self.assertIn("generate_test_cases", tool_names)
        self.assertIn("answer_document_question", tool_names)

    def test_tool_returns_lightweight_artifact_and_persists_suite(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                save_current_cache(store, metadata, "# 登录需求")
                suite = make_suite(metadata["document_id"])
                runtime = SimpleNamespace(
                    state={
                        "active_document": {
                            "document_id": metadata["document_id"],
                            "filename": metadata["filename"],
                            "size": metadata["size"],
                        }
                    }
                )
                with (
                    patch("case_agent.tools.store", store),
                    patch(
                        "case_agent.tools.generate_suite",
                        new=AsyncMock(return_value=suite),
                    ) as mocked_generator,
                ):
                    content, artifact = await generate_test_cases.coroutine(
                        tool_call_id="call_1",
                        runtime=runtime,
                        focus="异常流程",
                        locale="zh",
                    )
                mocked_generator.assert_awaited_once()
                self.assertIn("1 个测试点", content)
                self.assertEqual(artifact["type"], "test_case_suite")
                self.assertEqual(artifact["suite_id"], suite.suite_id)
                self.assertNotIn("cases", artifact)
                self.assertEqual(store.get_suite(suite.suite_id).cases[0].id, "TC-001")

        asyncio.run(run())

    def test_generation_emits_activity_distribution_and_persists_trace(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                save_current_cache(store, metadata, "# 登录需求")
                suite = make_suite(metadata["document_id"])
                runtime = SimpleNamespace(
                    state={
                        "active_document": {
                            "document_id": metadata["document_id"],
                            "filename": metadata["filename"],
                            "size": metadata["size"],
                        }
                    }
                )
                events = []
                with (
                    patch("case_agent.tools.store", store),
                    patch("case_agent.tools.get_stream_writer", return_value=events.append),
                    patch(
                        "case_agent.tools.generate_suite",
                        new=AsyncMock(return_value=suite),
                    ),
                ):
                    content, artifact = await generate_test_cases.coroutine(
                        tool_call_id="call_trace",
                        runtime=runtime,
                        focus="异常流程",
                        locale="zh",
                    )

                self.assertIn(
                    "优先级分布：P0 0 / P1 1 / P2 0 / P3 0",
                    content,
                )
                self.assertIn(
                    "测试类型分布：正向 0 / 反向 1 / 边界 0 / 权限 0 / 异常 0 / 状态转换 0",
                    content,
                )
                self.assertIn("锁定期间是否允许找回密码？", content)

                progress_stages = [
                    event["stage"]
                    for event in events
                    if event.get("type") == "test_case_progress"
                ]
                for stage in ("parsing", "analyzing", "saving", "complete"):
                    self.assertIn(stage, progress_stages)

                activities = [
                    event for event in events if event.get("type") == "activity_event"
                ]
                distributions = [
                    event for event in events if event.get("type") == "task_distribution"
                ]
                self.assertGreaterEqual(len(activities), 5)
                self.assertGreaterEqual(len(distributions), 3)
                self.assertGreaterEqual(
                    len([event for event in activities if event["item_id"] == "parse"]),
                    2,
                )

                timeline = artifact["timeline"]
                self.assertEqual(
                    len(timeline),
                    len({item["item_id"] for item in timeline}),
                )
                self.assertTrue(all(item["status"] == "done" for item in timeline))
                self.assertTrue(all(item["type"] == "activity_event" for item in timeline))
                self.assertTrue(
                    all(item["tool_call_id"] == "call_trace" for item in timeline)
                )
                kinds = {item["kind"] for item in timeline}
                self.assertEqual(
                    kinds,
                    {"thinking", "parse", "analyze", "generate", "save"},
                )
                by_id = {item["item_id"]: item for item in timeline}
                self.assertEqual(
                    by_id["analyze-summary"]["badge"],
                    {"text": "+1 测试点", "tone": "added"},
                )
                self.assertEqual(
                    by_id["generate-summary"]["badge"],
                    {"text": "+1 用例", "tone": "added"},
                )

                self.assertIsInstance(artifact["total_elapsed_ms"], int)
                self.assertGreaterEqual(artifact["total_elapsed_ms"], 0)
                self.assertEqual(distributions[-1], artifact["distribution"])
                distribution = artifact["distribution"]
                self.assertEqual(
                    [stage["id"] for stage in distribution["stages"]],
                    ["parse", "analyze", "generate", "save"],
                )
                self.assertTrue(
                    all(stage["status"] == "done" for stage in distribution["stages"])
                )
                self.assertEqual(distribution["point_count"], 1)
                self.assertEqual(distribution["case_count"], 1)
                self.assertEqual(distribution["question_count"], 1)
                self.assertEqual(
                    distribution["priority_counts"],
                    {"P0": 0, "P1": 1, "P2": 0, "P3": 0},
                )
                self.assertEqual(
                    distribution["category_counts"],
                    {
                        "positive": 0,
                        "negative": 1,
                        "boundary": 0,
                        "permission": 0,
                        "exception": 0,
                        "state_transition": 0,
                    },
                )

        asyncio.run(run())

    def test_generation_upserts_progress_items_and_streams_realtime_distribution(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                save_current_cache(store, metadata, "# 登录需求")
                suite = make_suite(metadata["document_id"])
                runtime = SimpleNamespace(
                    state={
                        "active_document": {
                            "document_id": metadata["document_id"],
                            "filename": metadata["filename"],
                            "size": metadata["size"],
                        }
                    }
                )
                empty_priorities = {"P0": 0, "P1": 0, "P2": 0, "P3": 0}
                empty_categories = {
                    "positive": 0,
                    "negative": 0,
                    "boundary": 0,
                    "permission": 0,
                    "exception": 0,
                    "state_transition": 0,
                }

                async def fake_generate_suite(parsed, document_metadata, **kwargs):
                    progress = kwargs["progress"]
                    # 新并发语义：running 的 current 为「已完成数」（起始为 0），done 的 current 为完成总数
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "analyzing",
                            "current": 0,
                            "total": 1,
                            "status": "running",
                            "points_added": 0,
                            "questions_added": 0,
                            "point_count": 0,
                            "question_count": 0,
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "analyzing",
                            "current": 1,
                            "total": 1,
                            "status": "done",
                            "segment": 1,
                            "points_added": 1,
                            "questions_added": 1,
                            "segment_points_added": 1,
                            "segment_questions_added": 1,
                            "point_count": 1,
                            "question_count": 1,
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "generating",
                            "current": 0,
                            "total": 1,
                            "status": "running",
                            "cases_added": 0,
                            "case_count": 0,
                            "priority_counts": empty_priorities,
                            "category_counts": empty_categories,
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "generating",
                            "current": 1,
                            "total": 1,
                            "status": "done",
                            "cases_added": 1,
                            "case_count": 1,
                            "priority_counts": {"P0": 0, "P1": 1, "P2": 0, "P3": 0},
                            "category_counts": {**empty_categories, "negative": 1},
                        }
                    )
                    return suite

                events = []
                with (
                    patch("case_agent.tools.store", store),
                    patch("case_agent.tools.get_stream_writer", return_value=events.append),
                    patch(
                        "case_agent.tools.generate_suite",
                        new=AsyncMock(side_effect=fake_generate_suite),
                    ),
                ):
                    _, artifact = await generate_test_cases.coroutine(
                        tool_call_id="call_realtime",
                        runtime=runtime,
                        focus="",
                        locale="zh",
                    )

                activities = [
                    event for event in events if event.get("type") == "activity_event"
                ]
                distributions = [
                    event for event in events if event.get("type") == "task_distribution"
                ]
                analyze_events = [
                    event for event in activities if event["item_id"] == "analyze-1"
                ]
                generate_events = [
                    event for event in activities if event["item_id"] == "generate-1"
                ]
                self.assertEqual(
                    [event["status"] for event in analyze_events],
                    ["running", "done"],
                )
                self.assertEqual(
                    analyze_events[-1]["badge"],
                    {"text": "+1 测试点", "tone": "added"},
                )
                self.assertEqual(
                    [event["status"] for event in generate_events],
                    ["running", "done"],
                )
                self.assertEqual(
                    generate_events[-1]["badge"],
                    {"text": "+1 用例", "tone": "added"},
                )

                timeline_ids = [item["item_id"] for item in artifact["timeline"]]
                self.assertIn("analyze-1", timeline_ids)
                self.assertIn("generate-1", timeline_ids)
                self.assertNotIn("analyze-summary", timeline_ids)
                self.assertNotIn("generate-summary", timeline_ids)

                analyze_stages = [
                    next(stage for stage in event["stages"] if stage["id"] == "analyze")
                    for event in distributions
                ]
                self.assertTrue(
                    any(
                        stage["status"] == "running"
                        and stage["current"] == 0
                        and stage["total"] == 1
                        for stage in analyze_stages
                    )
                )
                self.assertTrue(
                    any(
                        stage["status"] == "done"
                        and stage["current"] == 1
                        and stage["total"] == 1
                        for stage in analyze_stages
                    )
                )
                self.assertTrue(
                    any(
                        event["case_count"] == 0
                        and next(
                            stage
                            for stage in event["stages"]
                            if stage["id"] == "generate"
                        )["status"]
                        == "running"
                        for event in distributions
                    )
                )
                final_distribution = artifact["distribution"]
                self.assertEqual(final_distribution["case_count"], 1)
                self.assertEqual(final_distribution["priority_counts"]["P1"], 1)
                self.assertEqual(final_distribution["category_counts"]["negative"], 1)

        asyncio.run(run())

    def test_generation_failure_emits_error_activity_and_distribution(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                save_current_cache(store, metadata, "# 登录需求")
                suite = make_suite(metadata["document_id"])
                runtime = SimpleNamespace(
                    state={
                        "active_document": {
                            "document_id": metadata["document_id"],
                            "filename": metadata["filename"],
                            "size": metadata["size"],
                        }
                    }
                )

                async def failing_generate_suite(parsed, document_metadata, **kwargs):
                    await kwargs["progress"](
                        {
                            "type": "test_case_progress",
                            "stage": "analyzing",
                            "current": 0,
                            "total": 2,
                            "status": "running",
                            "points_added": 0,
                            "questions_added": 0,
                            "point_count": 0,
                            "question_count": 0,
                        }
                    )
                    raise CaseAgentError("llm_unavailable", "模型不可用", 503)

                events = []
                with (
                    patch("case_agent.tools.store", store),
                    patch("case_agent.tools.get_stream_writer", return_value=events.append),
                    patch(
                        "case_agent.tools.generate_suite",
                        new=AsyncMock(side_effect=failing_generate_suite),
                    ),
                ):
                    content, artifact = await generate_test_cases.coroutine(
                        tool_call_id="call_error",
                        runtime=runtime,
                        focus="",
                        locale="zh",
                    )

                self.assertIn("生成失败（llm_unavailable）：模型不可用", content)
                self.assertIsNone(artifact)
                activities = [
                    event for event in events if event.get("type") == "activity_event"
                ]
                analyze_events = [
                    event for event in activities if event["item_id"] == "analyze-1"
                ]
                self.assertEqual(
                    [event["status"] for event in analyze_events],
                    ["running", "error"],
                )
                self.assertEqual(analyze_events[-1]["detail"], "模型不可用")
                distributions = [
                    event for event in events if event.get("type") == "task_distribution"
                ]
                last_distribution = distributions[-1]
                analyze_stage = next(
                    stage
                    for stage in last_distribution["stages"]
                    if stage["id"] == "analyze"
                )
                self.assertEqual(analyze_stage["status"], "error")
                self.assertEqual(last_distribution["stages"][0]["status"], "done")
                self.assertEqual(last_distribution["stages"][2]["status"], "pending")
                failed = [
                    event
                    for event in events
                    if event.get("type") == "test_case_progress"
                    and event.get("stage") == "failed"
                ]
                self.assertEqual(failed[-1]["failed_stage"], "analyzing")

        asyncio.run(run())

    def test_summary_lists_distributions_and_limits_open_questions(self):
        suite = make_suite().model_copy(
            update={"open_questions": [f"待确认问题 {index}" for index in range(1, 8)]}
        )
        summary = _summary(suite)
        self.assertIn("优先级分布：P0 0 / P1 1 / P2 0 / P3 0", summary)
        self.assertIn("测试类型分布：正向 0 / 反向 1", summary)
        self.assertIn("待确认问题 5", summary)
        self.assertNotIn("待确认问题 6", summary)
        self.assertIn("其余 2 个问题", summary)

    def test_document_question_uses_parsed_content(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("旅行.md", "# 旅行".encode())
                save_current_cache(
                    store,
                    metadata,
                    "# 旅行\n第 3 页图片描述：印度游学，菩提迦耶、瓦拉纳西。",
                )
                runtime = SimpleNamespace(
                    state={
                        "active_document": {
                            "document_id": metadata["document_id"],
                            "filename": metadata["filename"],
                            "size": metadata["size"],
                        }
                    }
                )
                with (
                    patch("case_agent.tools.store", store),
                    patch(
                        "case_agent.tools.answer_question",
                        new=AsyncMock(return_value="他们去了印度。"),
                    ) as mocked_answer,
                ):
                    events = []
                    with patch("case_agent.tools.get_stream_writer", return_value=events.append):
                        answer = await answer_document_question.coroutine(
                            tool_call_id="call_qa",
                            runtime=runtime,
                            question="他们去哪里旅游了？",
                        )
                self.assertEqual(answer, "他们去了印度。")
                mocked_answer.assert_awaited_once()
                self.assertIn("菩提迦耶", mocked_answer.await_args.args[0].markdown)
                self.assertEqual(mocked_answer.await_args.args[1], "他们去哪里旅游了？")
                self.assertEqual(events[-1]["stage"], "complete")
                self.assertTrue(events[-1]["cached"])
                self.assertIn("answering", [event["stage"] for event in events])

        asyncio.run(run())

    def test_same_content_reuses_shared_cache_across_document_ids(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                first = store.save_document("第一份.md", "# 相同内容".encode())
                second = store.save_document("第二份.md", "# 相同内容".encode())
                parsed = ParsedDocument(filename="第一份.md", markdown="# 相同内容\n解析结果")
                events = []
                with (
                    patch("case_agent.tools.store", store),
                    patch(
                        "case_agent.tools.DocumentParser.convert",
                        new=AsyncMock(return_value=parsed),
                    ) as mocked_convert,
                ):
                    await _load_parsed_document(first["document_id"])
                    _, second_parsed = await _load_parsed_document(
                        second["document_id"], events.append
                    )
                mocked_convert.assert_awaited_once()
                self.assertEqual(second_parsed.markdown, "# 相同内容\n解析结果")
                self.assertTrue(events[-1]["cached"])
                self.assertEqual(events[-1]["cache_source"], "shared")

        asyncio.run(run())

    def test_concurrent_identical_documents_parse_only_once(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                first = store.save_document("并发一.md", "# 并发缓存".encode())
                second = store.save_document("并发二.md", "# 并发缓存".encode())

                async def convert(filename, content, progress=None):
                    await asyncio.sleep(0.02)
                    return ParsedDocument(filename=filename, markdown="# 并发缓存\n解析结果")

                with (
                    patch("case_agent.tools.store", store),
                    patch(
                        "case_agent.tools.DocumentParser.convert",
                        new=AsyncMock(side_effect=convert),
                    ) as mocked_convert,
                ):
                    await asyncio.gather(
                        _load_parsed_document(first["document_id"]),
                        _load_parsed_document(second["document_id"]),
                    )
                self.assertEqual(mocked_convert.await_count, 1)

        asyncio.run(run())

    def test_tool_without_document_guides_upload(self):
        async def run():
            content, artifact = await generate_test_cases.coroutine(
                tool_call_id="call_1",
                runtime=SimpleNamespace(state={}),
                focus="",
                locale="zh",
            )
            self.assertIn("上传需求文档", content)
            self.assertIsNone(artifact)
            answer = await answer_document_question.coroutine(
                tool_call_id="call_without_document",
                runtime=SimpleNamespace(state={}),
                question="文档讲了什么？",
            )
            self.assertIn("上传", answer)

        asyncio.run(run())

    def test_out_of_order_concurrent_segments_and_batches_do_not_crash(self):
        """并发分段/分批乱序完成（如第 2 段先于第 1 段返回）不得触发 ValueError 导致 internal_error。"""
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("大文档.md", "# 贷款需求".encode())
                save_current_cache(store, metadata, "# 贷款需求")
                suite = make_suite(metadata["document_id"])
                runtime = SimpleNamespace(
                    state={
                        "active_document": {
                            "document_id": metadata["document_id"],
                            "filename": metadata["filename"],
                            "size": metadata["size"],
                        }
                    }
                )
                empty_priorities = {"P0": 0, "P1": 0, "P2": 0, "P3": 0}
                empty_categories = {
                    "positive": 0,
                    "negative": 0,
                    "boundary": 0,
                    "permission": 0,
                    "exception": 0,
                    "state_transition": 0,
                }

                async def out_of_order_generate_suite(parsed, document_metadata, **kwargs):
                    progress = kwargs["progress"]
                    # Total=2, start creates analyze-1; then segment=2 finishes BEFORE segment=1!
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "analyzing",
                            "current": 0,
                            "total": 2,
                            "status": "running",
                            "points_added": 0,
                            "questions_added": 0,
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "analyzing",
                            "current": 1,
                            "total": 2,
                            "status": "running",
                            "segment": 2,
                            "points_added": 3,
                            "questions_added": 1,
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "analyzing",
                            "current": 2,
                            "total": 2,
                            "status": "done",
                            "segment": 1,
                            "points_added": 5,
                            "questions_added": 2,
                            "segment_points_added": 2,
                            "segment_questions_added": 1,
                            "point_count": 5,
                            "question_count": 2,
                        }
                    )
                    # Total=2 batches; batch=2 finishes BEFORE batch=1!
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "generating",
                            "current": 0,
                            "total": 2,
                            "status": "running",
                            "cases_added": 0,
                            "case_count": 0,
                            "priority_counts": empty_priorities,
                            "category_counts": empty_categories,
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "generating",
                            "current": 1,
                            "total": 2,
                            "status": "running",
                            "batch": 2,
                            "cases_added": 4,
                            "case_count": 4,
                            "priority_counts": {"P0": 0, "P1": 4, "P2": 0, "P3": 0},
                            "category_counts": {**empty_categories, "positive": 4},
                        }
                    )
                    await progress(
                        {
                            "type": "test_case_progress",
                            "stage": "generating",
                            "current": 2,
                            "total": 2,
                            "status": "done",
                            "batch": 1,
                            "cases_added": 7,
                            "segment_cases_added": 3,
                            "case_count": 7,
                            "priority_counts": {"P0": 1, "P1": 6, "P2": 0, "P3": 0},
                            "category_counts": {**empty_categories, "positive": 4, "negative": 3},
                        }
                    )
                    return suite

                with (
                    patch("case_agent.tools.store", store),
                    patch("case_agent.tools.get_stream_writer", return_value=lambda _: None),
                    patch(
                        "case_agent.tools.generate_suite",
                        new=AsyncMock(side_effect=out_of_order_generate_suite),
                    ),
                ):
                    content, artifact = await generate_test_cases.coroutine(
                        tool_call_id="call_ooo",
                        runtime=runtime,
                        focus="",
                        locale="zh",
                    )
                self.assertIsNotNone(artifact, content)
                ids = {item["item_id"] for item in artifact["timeline"]}
                self.assertIn("analyze-1", ids)
                self.assertIn("analyze-2", ids)
                self.assertIn("generate-1", ids)
                self.assertIn("generate-2", ids)

        asyncio.run(run())

    def test_document_context_middleware_annotates_latest_turn_without_mutating_state(self):
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        from case_agent.middleware import DocumentContextMiddleware

        orig_human = HumanMessage(content="下单类接口输出细粒度的测试用例")
        pinned = HumanMessage(
            content="pinned skill body",
            additional_kwargs={"lc_source": "pinned_skill"},
        )
        req_messages = [
            HumanMessage(content="首轮无文档请求"),
            AIMessage(content="当前会话还没有附加需求文档，请先上传。"),
            orig_human,
            pinned,
        ]
        captured = {}

        class FakeRequest:
            def __init__(self):
                self.state = {
                    "active_document": {
                        "document_id": "doc_1",
                        "filename": "快递鸟接口技术文档v6.0.pdf",
                        "size": 1428715,
                    }
                }
                self.system_message = SystemMessage(content="BASE_SYSTEM")
                self.messages = req_messages

            def override(self, **kwargs):
                captured.update(kwargs)
                return self

        DocumentContextMiddleware._request_with_context(FakeRequest())
        # 原消息对象不得被就地修改
        self.assertEqual(orig_human.content, "下单类接口输出细粒度的测试用例")
        # 必须标注在真正的最新用户 HumanMessage 上（跳过 pinned_skill）
        annotated = captured["messages"]
        self.assertIn("快递鸟接口技术文档v6.0.pdf", annotated[2].content)
        self.assertIn("下单类接口输出细粒度的测试用例", annotated[2].content)
        self.assertEqual(annotated[3].content, "pinned skill body")
        self.assertIn("快递鸟接口技术文档v6.0.pdf", str(captured["system_message"].content))


if __name__ == "__main__":
    unittest.main()
