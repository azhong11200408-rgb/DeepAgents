import asyncio
import json
import unittest

from case_agent.errors import CaseAgentError
from case_agent.schemas import Analysis, CaseBatch, ParsedDocument
from case_agent.services.generator import generate_suite, split_document
from case_agent.services.validation import (
    OutputIssue,
    parse_and_validate_json,
    schema_issue,
    validate_analysis,
)
from pydantic import ValidationError
from tests.factories import make_metadata


SOURCE = """# 登录需求
连续五次密码错误后锁定账户 30 分钟。
锁定期间禁止登录。
"""


class FakeInvoke:
    def __init__(self, missing_coverage=False, empty=False):
        self.missing_coverage = missing_coverage
        self.empty = empty
        self.calls = []

    async def __call__(self, schema, messages):
        self.calls.append(schema)
        if schema is Analysis:
            if self.empty:
                return Analysis(points=[], open_questions=[])
            return Analysis.model_validate(
                {
                    "points": [
                        {
                            "title": "失败锁定",
                            "business_rule": "连续五次密码错误后锁定账户 30 分钟",
                            "scenario": "验证连续失败后的账户状态",
                            "source_ids": [1],
                        },
                        {
                            "title": "锁定期登录",
                            "business_rule": "锁定期间禁止登录",
                            "scenario": "锁定期提交正确密码",
                            "source_ids": [1],
                        },
                    ],
                    "open_questions": ["是否允许找回密码？"],
                }
            )
        # Correction turns append feedback; original input remains messages[1].
        payload = json.loads(messages[1][1])
        points = payload["points"][:1] if self.missing_coverage else payload["points"]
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
                        "steps": [
                            {
                                "action": "按场景执行登录",
                                "expected_result": "系统表现符合对应业务规则",
                            }
                        ],
                        "assumptions": [],
                    }
                    for point in points
                ]
            }
        )


class GeneratorTests(unittest.TestCase):
    def test_split_document_progresses_with_overlap(self):
        markdown = "\n".join(f"第 {index} 条需求" for index in range(2000))
        chunks = split_document(markdown, size=600)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks).count("第 0 条需求"), 1)
        self.assertTrue(all(chunk.strip() for chunk in chunks))

    def test_two_stage_generation_covers_points_and_copies_sources(self):
        events = []

        async def progress(event):
            events.append(event)

        suite = asyncio.run(
            generate_suite(
                ParsedDocument(filename="登录需求.md", markdown=SOURCE),
                make_metadata(),
                suite_id="suite_" + "b" * 32,
                model_id="deepseek-chat",
                focus="异常流程",
                invoke=FakeInvoke(),
                progress=progress,
            )
        )
        self.assertEqual([point.id for point in suite.points], ["TP-001", "TP-002"])
        self.assertEqual([case.point_id for case in suite.cases], ["TP-001", "TP-002"])
        self.assertIn("连续五次", suite.points[0].source_excerpt)
        self.assertEqual(suite.focus, "异常流程")
        self.assertEqual(events[0]["stage"], "analyzing")
        self.assertEqual(events[-1]["stage"], "generating")

    def test_progress_events_carry_running_and_done_distribution_snapshots(self):
        events = []

        async def progress(event):
            events.append(event)

        asyncio.run(
            generate_suite(
                ParsedDocument(filename="登录需求.md", markdown=SOURCE),
                make_metadata(),
                suite_id="suite_" + "b" * 32,
                model_id="deepseek-chat",
                invoke=FakeInvoke(),
                progress=progress,
            )
        )
        analyzing = [event for event in events if event["stage"] == "analyzing"]
        generating = [event for event in events if event["stage"] == "generating"]

        self.assertEqual([event["status"] for event in analyzing], ["running", "done"])
        self.assertEqual(analyzing[0]["points_added"], 0)
        self.assertEqual(analyzing[-1]["points_added"], 2)
        self.assertEqual(analyzing[-1]["questions_added"], 1)
        self.assertEqual(analyzing[-1]["point_count"], 2)
        self.assertEqual(analyzing[-1]["question_count"], 1)

        self.assertEqual([event["status"] for event in generating], ["running", "done"])
        self.assertEqual(generating[-1]["cases_added"], 2)
        self.assertEqual(generating[-1]["case_count"], 2)
        self.assertEqual(
            generating[-1]["priority_counts"],
            {"P0": 0, "P1": 2, "P2": 0, "P3": 0},
        )
        self.assertEqual(
            generating[-1]["category_counts"],
            {
                "positive": 0,
                "negative": 2,
                "boundary": 0,
                "permission": 0,
                "exception": 0,
                "state_transition": 0,
            },
        )

    def test_missing_point_coverage_fails_after_correction(self):
        with self.assertRaises(CaseAgentError) as caught:
            asyncio.run(
                generate_suite(
                    ParsedDocument(filename="登录需求.md", markdown=SOURCE),
                    make_metadata(),
                    suite_id="suite_" + "b" * 32,
                    model_id="deepseek-chat",
                    invoke=FakeInvoke(missing_coverage=True),
                )
            )
        self.assertEqual(caught.exception.code, "llm_coverage_invalid")

    def test_no_points_is_a_clear_user_error(self):
        with self.assertRaises(CaseAgentError) as caught:
            asyncio.run(
                generate_suite(
                    ParsedDocument(filename="空白.md", markdown=SOURCE),
                    make_metadata(),
                    suite_id="suite_" + "b" * 32,
                    model_id="deepseek-chat",
                    invoke=FakeInvoke(empty=True),
                )
            )
        self.assertEqual(caught.exception.code, "no_test_points")

    def test_parse_and_validate_json_sanitizes_wide_sources_fences_and_extras(self):
        raw = """```json
        {
          "extra_top": "ignored",
          "points": [
            {
              "id": "ignored_id",
              "title": "电子面单参数校验",
              "business_rule": "支持多家快递公司参数规则",
              "scenario": "全量字段校验",
              "source_ids": ["1", 2, 3, 4, 5, 6],
              "note": "extra field"
            },
          ],
          "open_questions": ["  待确认超时时间 ", ""],
        }
        ```"""
        parsed = parse_and_validate_json(Analysis, raw, source_count=6)
        validate_analysis(parsed, 6)
        self.assertEqual(len(parsed.points), 1)
        self.assertEqual(parsed.points[0].source_ids, [1, 2, 3, 4])
        self.assertEqual(parsed.open_questions, ["待确认超时时间"])

    def test_parse_and_validate_json_keeps_out_of_range_sources_rejected(self):
        raw = json.dumps(
            {
                "points": [
                    {
                        "title": "越界引用",
                        "business_rule": "规则",
                        "scenario": "场景",
                        "source_ids": [99],
                    }
                ],
                "open_questions": [],
            }
        )
        parsed = parse_and_validate_json(Analysis, raw, source_count=6)
        with self.assertRaises(OutputIssue) as caught:
            validate_analysis(parsed, 6)
        self.assertEqual(caught.exception.code, "llm_source_invalid")

    def test_parse_and_validate_case_batch_normalizes_lists_and_case(self):
        raw = json.dumps(
            {
                "cases": [
                    {
                        "point_id": "TP-001",
                        "title": "验证接口签名",
                        "priority": "p0",
                        "category": "Negative ",
                        "preconditions": ["", "   "],
                        "test_data": "AppKey=123",
                        "steps": [
                            {"action": "提交错误签名", "expected_result": "返回 102 校验失败", "extra": 1}
                        ],
                        "assumptions": [""],
                        "unexpected_key": True,
                    }
                ]
            }
        )
        batch = parse_and_validate_json(CaseBatch, raw)
        self.assertEqual(batch.cases[0].priority, "P0")
        self.assertEqual(batch.cases[0].category, "negative")
        self.assertEqual(batch.cases[0].preconditions, ["无"])
        self.assertEqual(batch.cases[0].test_data, ["AppKey=123"])
        self.assertEqual(batch.cases[0].assumptions, [])

    def test_schema_issue_preserves_real_field_paths(self):
        with self.assertRaises(ValidationError) as caught:
            Analysis.model_validate(
                {
                    "points": [
                        {
                            "title": "规则",
                            "business_rule": "内容",
                            "scenario": "场景",
                            "source_ids": [1, 2, 3, 4, 5],
                        }
                    ]
                }
            )
        issue = schema_issue(caught.exception)
        self.assertEqual(issue.code, "llm_schema_invalid")
        self.assertEqual(issue.details["issues"][0]["path"], "points.0.source_ids")

    def test_analyze_and_case_batch_half_split_fallback_recovers_from_schema_failure(self):
        long_markdown = "\n".join(
            f"规则 {i}：接口字段 field_{i} 长度上限为 {i + 10} 字符，超长时返回 103 格式错误。"
            for i in range(90)
        )
        split_seen = {"analysis": 0, "cases": 0}

        async def flaky_invoke(schema, messages):
            payload = json.loads(messages[1][1])
            if schema is Analysis:
                # 首次大块（>=4 个 source block）故意返回损坏 JSON，拆半后成功
                if len(payload["sources"]) >= 4:
                    split_seen["analysis"] += 1
                    return Analysis.model_validate_json("{broken")
                first_text = payload["sources"][0]["text"]
                tag = first_text[:12]
                return Analysis.model_validate(
                    {
                        "points": [
                            {
                                "title": f"子段测试点-{tag}",
                                "business_rule": f"业务规则-{tag}",
                                "scenario": f"校验场景-{tag}",
                                "source_ids": [1],
                            }
                        ],
                        "open_questions": [],
                    }
                )
            # Stage 2：多点批次故意触发截断，拆为单点批次后成功
            if len(payload["points"]) > 1:
                split_seen["cases"] += 1
                raise CaseAgentError("llm_output_truncated", "输出超长", 502)
            point = payload["points"][0]
            return CaseBatch.model_validate(
                {
                    "cases": [
                        {
                            "point_id": point["id"],
                            "title": f"验证{point['title']}",
                            "priority": "P1",
                            "category": "boundary",
                            "preconditions": ["服务已启动"],
                            "test_data": ["长度超限输入"],
                            "steps": [
                                {
                                    "action": "提交超长字段值",
                                    "expected_result": "返回 103 格式错误",
                                }
                            ],
                            "assumptions": [],
                        }
                    ]
                }
            )

        suite = asyncio.run(
            generate_suite(
                ParsedDocument(filename="大接口文档.md", markdown=long_markdown),
                make_metadata(),
                suite_id="suite_" + "c" * 32,
                model_id="deepseek-chat",
                invoke=flaky_invoke,
            )
        )
        self.assertGreater(split_seen["analysis"], 0)
        self.assertGreater(split_seen["cases"], 0)
        self.assertGreaterEqual(len(suite.points), 2)
        self.assertEqual(len(suite.cases), len(suite.points))

    def test_checkpoint_resumes_stage1_and_stage2_after_partial_batch_failure(self):
        import tempfile
        import httpx
        from case_agent.services.checkpoints import CheckpointStore
        from case_agent.services.generator import _is_transient_llm_error

        self.assertTrue(_is_transient_llm_error(httpx.RemoteProtocolError("peer closed")))

        with tempfile.TemporaryDirectory() as tmp:
            cp_store = CheckpointStore(tmp)
            call_counts = {"analysis": 0, "batch_points": []}
            fail_second_batch = {"enabled": True}

            async def resuming_invoke(schema, messages):
                payload = json.loads(messages[1][1])
                if schema is Analysis:
                    call_counts["analysis"] += 1
                    # 生成 4 个测试点 -> Stage 2 按 3 点/批拆成 2 个批次（3 + 1）
                    return Analysis.model_validate(
                        {
                            "points": [
                                {
                                    "title": f"测试点 {i}",
                                    "business_rule": f"业务规则 {i}",
                                    "scenario": f"测试场景 {i}",
                                    "source_ids": [1],
                                }
                                for i in range(1, 5)
                            ],
                            "open_questions": ["待确认项 A"],
                        }
                    )
                pids = [p["id"] for p in payload["points"]]
                call_counts["batch_points"].append(pids)
                if fail_second_batch["enabled"] and "TP-004" in pids:
                    raise CaseAgentError("llm_unavailable", "模拟第 2 批断流", 503)
                return CaseBatch.model_validate(
                    {
                        "cases": [
                            {
                                "point_id": pid,
                                "title": f"验证 {pid}",
                                "priority": "P1",
                                "category": "positive",
                                "preconditions": ["已就绪"],
                                "test_data": [],
                                "steps": [{"action": "执行", "expected_result": "返回 200"}],
                                "assumptions": [],
                            }
                            for pid in pids
                        ]
                    }
                )

            # 第 1 次运行：Stage 1 完成、Stage 2 第 1 批完成、第 2 批失败并保留断点
            with self.assertRaises(CaseAgentError) as caught:
                asyncio.run(
                    generate_suite(
                        ParsedDocument(filename="断点测试.md", markdown=SOURCE),
                        make_metadata(),
                        suite_id="suite_" + "d" * 32,
                        model_id="deepseek-chat",
                        invoke=resuming_invoke,
                        checkpoint_store=cp_store,
                    )
                )
            self.assertEqual(caught.exception.code, "llm_unavailable")
            self.assertEqual(call_counts["analysis"], 1)
            self.assertEqual(caught.exception.details.get("completed_batches"), 1)
            self.assertEqual(caught.exception.details.get("total_batches"), 2)

            # 第 2 次重试：应 0 次调用 Stage 1、跳过已完成第 1 批，只跑第 2 批并清理断点
            fail_second_batch["enabled"] = False
            call_counts["batch_points"].clear()
            suite = asyncio.run(
                generate_suite(
                    ParsedDocument(filename="断点测试.md", markdown=SOURCE),
                    make_metadata(),
                    suite_id="suite_" + "e" * 32,
                    model_id="deepseek-chat",
                    invoke=resuming_invoke,
                    checkpoint_store=cp_store,
                )
            )
            self.assertEqual(call_counts["analysis"], 1)  # Stage 1 未重跑
            self.assertEqual(call_counts["batch_points"], [["TP-004"]])  # 仅跑了失败的第 2 批
            self.assertEqual(len(suite.points), 4)
            self.assertEqual([c.point_id for c in suite.cases], ["TP-001", "TP-002", "TP-003", "TP-004"])
            self.assertEqual(list(cp_store.root.glob("*.json")), [])  # 成功后断点自动清理


if __name__ == "__main__":
    unittest.main()
