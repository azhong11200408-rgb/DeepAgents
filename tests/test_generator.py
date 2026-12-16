import asyncio
import json
import unittest

from case_agent.errors import CaseAgentError
from case_agent.schemas import Analysis, CaseBatch, ParsedDocument
from case_agent.services.generator import generate_suite, split_document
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


if __name__ == "__main__":
    unittest.main()
