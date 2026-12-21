import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from starlette.testclient import TestClient

import case_agent.agent as agent_module
from case_agent.api import app
from case_agent.errors import CaseAgentError
from case_agent.middleware import ReloadEditedSkillsMiddleware
from case_agent.schemas import Analysis, CaseBatch, ParsedDocument, Step
from case_agent.schemas import TestCase as CaseModel
from case_agent.schemas import TestPoint as PointModel
from case_agent.schemas import TestSuite as SuiteModel
from case_agent.services.generator import generate_suite
from case_agent.services.skills_loader import (
    BUILTIN_SKILLS_DIR,
    SKILLS_ROOT,
    TEAM_SKILLS_DIR,
    list_available_skills,
    load_skill_guidance,
)
from case_agent.services.storage import DocumentStore
from case_agent.services.suite_auditor import audit_test_suite
from case_agent.tools import _summary, audit_latest_suite, generate_test_cases
from tests.factories import make_metadata, make_suite


EXPECTED_BUILTIN = {
    "qa-test-design-core",
    "qa-mobile-app",
    "qa-commerce-transaction",
    "qa-security-auth",
    "qa-change-regression",
    "qa-suite-review",
    "qa-test-report",
}
EXPECTED_TEAM = {"qa-defect-patterns"}
GENERATION_SKILLS = {
    "qa-test-design-core",
    "qa-mobile-app",
    "qa-commerce-transaction",
    "qa-security-auth",
    "qa-change-regression",
    "qa-defect-patterns",
}


def _frontmatter(skill_file: Path) -> tuple[dict, str]:
    text = skill_file.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    return yaml.safe_load(parts[1]), parts[2]


def _case(
    case_id: str,
    point_id: str,
    title: str,
    *,
    priority: str = "P1",
    category: str = "positive",
    expected: str = "页面顶部展示「保存成功」提示，列表新增 1 条记录且状态为「待审核」",
    action: str = "填写全部必填项并点击提交",
    test_data: list[str] | None = None,
    assumptions: list[str] | None = None,
) -> CaseModel:
    return CaseModel(
        id=case_id,
        point_id=point_id,
        title=title,
        priority=priority,
        category=category,
        preconditions=["测试账号已登录，存在可操作数据"],
        test_data=["测试数据 A"] if test_data is None else test_data,
        steps=[Step(action=action, expected_result=expected)],
        assumptions=assumptions or [],
    )


def _point(point_id: str) -> PointModel:
    return PointModel(
        id=point_id,
        title=f"测试点 {point_id}",
        business_rule="业务规则描述",
        scenario="测试场景描述",
        source_excerpt="原文依据。",
        source_chunk=1,
    )


def _suite_with(cases: list[CaseModel], points: list[PointModel], **updates) -> SuiteModel:
    base = make_suite()
    return base.model_copy(update={"points": points, "cases": cases, **updates})


class SkillBundleTests(unittest.TestCase):
    def test_exactly_eight_skills_in_builtin_and_team_directories(self):
        builtin = {p.parent.name for p in BUILTIN_SKILLS_DIR.glob("*/SKILL.md")}
        team = {p.parent.name for p in TEAM_SKILLS_DIR.glob("*/SKILL.md")}
        self.assertEqual(builtin, EXPECTED_BUILTIN)
        self.assertEqual(team, EXPECTED_TEAM)
        self.assertEqual(len(list(SKILLS_ROOT.rglob("SKILL.md"))), 8)

    def test_frontmatter_fields_and_include_tools_string(self):
        for skill_file in sorted(SKILLS_ROOT.rglob("SKILL.md")):
            with self.subTest(skill=skill_file.parent.name):
                front, body = _frontmatter(skill_file)
                self.assertEqual(front["name"], skill_file.parent.name)
                self.assertIsInstance(front["description"], str)
                self.assertGreater(len(front["description"].strip()), 40)
                metadata = front["metadata"]
                self.assertIsInstance(metadata, dict)
                self.assertTrue(metadata["display_name"])
                self.assertTrue(metadata["category"])
                self.assertTrue(metadata["stage"])
                self.assertTrue(metadata["version"])
                if skill_file.parent.name in {"qa-suite-review", "qa-test-report"}:
                    self.assertIsInstance(metadata["include_tools"], str)
                    self.assertEqual(metadata["include_tools"], "audit_latest_suite")
                    self.assertEqual(metadata["stage"], "report" if skill_file.parent.name == "qa-test-report" else "review")
                else:
                    self.assertNotIsInstance(metadata.get("include_tools"), list)
                lines = skill_file.read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(lines), 120)
                self.assertLessEqual(len(lines), 240)
                self.assertTrue(body.strip())

    def test_generation_skills_have_required_sections_and_anti_pattern_pairs(self):
        for skill_file in sorted(SKILLS_ROOT.rglob("SKILL.md")):
            if skill_file.parent.name not in GENERATION_SKILLS:
                continue
            with self.subTest(skill=skill_file.parent.name):
                _, body = _frontmatter(skill_file)
                for heading in (
                    "## 触发与组合策略",
                    "## 分析阶段规则（测试点提取）",
                    "## 生成阶段规则（测试用例编写）",
                    "## 反模式与禁区",
                    "## 参考资料",
                ):
                    self.assertIn(heading, body)
                anti = body.split("## 反模式与禁区", 1)[1].split("## 参考资料", 1)[0]
                self.assertGreaterEqual(anti.count("✗"), 2)
                self.assertGreaterEqual(anti.count("✓"), 2)
                self.assertIn("`", body)
                self.assertRegex(body, r"references/[a-z0-9-]+\.md")
                for ref in set(re.findall(r"references/[a-z0-9-]+\.md", body)):
                    self.assertTrue((skill_file.parent / ref).is_file(), ref)

    def test_skill_specific_requirements(self):
        core = (BUILTIN_SKILLS_DIR / "qa-test-design-core" / "SKILL.md").read_text(encoding="utf-8")
        for concept in ("off-by-one", "前后端校验不一致", "竞态", "分页", "缓存", "截断", "回滚", "10%–30%"):
            self.assertIn(concept, core)
        review = (BUILTIN_SKILLS_DIR / "qa-suite-review" / "SKILL.md").read_text(encoding="utf-8")
        for phrase in ("audit_latest_suite", "TC-ID", "TP-ID", "focus 提示词", "漏测", "冒烟集"):
            self.assertIn(phrase, review)
        report = (BUILTIN_SKILLS_DIR / "qa-test-report" / "SKILL.md").read_text(encoding="utf-8")
        for phrase in (
            "audit_latest_suite",
            "[!CAUTION]",
            "[!WARNING]",
            "[!TIP]",
            "测试设计 / 提测准入报告",
            "版本发布 Go/No-Go 报告",
            "NO-GO",
            "CONDITIONAL GO",
            "GO",
            "references/report-templates.md",
            "待执行（尚未提供执行结果）",
        ):
            self.assertIn(phrase, report)
        self.assertIn("5 条硬性发布准出红线", report)
        templates = (BUILTIN_SKILLS_DIR / "qa-test-report" / "references" / "report-templates.md").read_text(encoding="utf-8")
        for phrase in ("G1", "G2", "G3", "G4", "G5", "回滚预案", "观测指标"):
            self.assertIn(phrase, templates)
        escaped = (
            TEAM_SKILLS_DIR / "qa-defect-patterns" / "references" / "escaped-bugs.md"
        ).read_text(encoding="utf-8")
        self.assertIn("## EB-001", escaped)
        self.assertIn("## EB-002", escaped)
        for field in ("来源", "适用场景", "触发条件", "漏测原因", "避坑检查项", "推荐用例断言", "关键词"):
            self.assertIn(field, escaped)
        for name in (
            "qa-mobile-app",
            "qa-commerce-transaction",
            "qa-security-auth",
            "qa-change-regression",
        ):
            self.assertTrue((BUILTIN_SKILLS_DIR / name / "references").is_dir())
        self.assertTrue(
            any((BUILTIN_SKILLS_DIR / name / "references").glob("*.md"))
            for name in ("qa-mobile-app", "qa-commerce-transaction", "qa-security-auth", "qa-change-regression")
        )


class SkillLoaderTests(unittest.TestCase):
    def test_list_available_skills_order_and_fields(self):
        skills = list_available_skills()
        self.assertEqual(len(skills), 8)
        names = [skill["name"] for skill in skills]
        self.assertEqual(len(names), len(set(names)))
        by_name = {skill["name"]: skill for skill in skills}
        self.assertEqual(set(by_name), EXPECTED_BUILTIN | EXPECTED_TEAM)
        self.assertEqual(by_name["qa-suite-review"]["include_tools"], ["audit_latest_suite"])
        self.assertEqual(by_name["qa-test-report"]["include_tools"], ["audit_latest_suite"])
        self.assertEqual(by_name["qa-test-design-core"]["include_tools"], [])
        self.assertTrue(by_name["qa-defect-patterns"]["writable"])
        self.assertEqual(by_name["qa-defect-patterns"]["source"], "team")
        self.assertFalse(by_name["qa-test-design-core"]["writable"])
        self.assertTrue(all("_path" not in skill for skill in skills))
        builtin_indexes = [i for i, n in enumerate(names) if n in EXPECTED_BUILTIN]
        team_indexes = [i for i, n in enumerate(names) if n in EXPECTED_TEAM]
        self.assertLess(max(builtin_indexes), min(team_indexes))

    def test_team_skill_overrides_builtin_with_same_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            builtin_dir = root / "builtin"
            team_dir = root / "team"
            (builtin_dir / "qa-test-design-core").mkdir(parents=True)
            (team_dir / "qa-test-design-core").mkdir(parents=True)
            (builtin_dir / "qa-test-design-core" / "SKILL.md").write_text(
                "---\nname: qa-test-design-core\ndescription: 内置版本说明\nmetadata:\n  display_name: 内置版\n  category: core\n  stage: both\n---\n\n## 分析阶段规则（测试点提取）\n内置分析规则\n",
                encoding="utf-8",
            )
            (team_dir / "qa-test-design-core" / "SKILL.md").write_text(
                "---\nname: qa-test-design-core\ndescription: 团队覆盖版本说明\nmetadata:\n  display_name: 团队版\n  category: core\n  stage: both\n---\n\n## 分析阶段规则（测试点提取）\n团队分析规则\n",
                encoding="utf-8",
            )
            with (
                patch("case_agent.services.skills_loader.BUILTIN_SKILLS_DIR", builtin_dir),
                patch("case_agent.services.skills_loader.TEAM_SKILLS_DIR", team_dir),
            ):
                skills = list_available_skills()
                self.assertEqual(len(skills), 1)
                self.assertEqual(skills[0]["display_name"], "团队版")
                self.assertEqual(skills[0]["source"], "team")
                guidance = load_skill_guidance(["qa-test-design-core"])
                self.assertIn("团队分析规则", guidance.analysis_rules)
                self.assertNotIn("内置分析规则", guidance.analysis_rules)

    def test_load_skill_guidance_whitelists_dedupes_and_limits(self):
        guidance = load_skill_guidance(
            [
                "qa-test-design-core",
                "../qa-suite-review",
                "/etc/passwd",
                "__import__('os')",
                "qa-suite-review",
                "qa-test-report",
                "qa-test-design-core",
                "qa-mobile-app",
                "qa-commerce-transaction",
                "qa-change-regression",
            ]
        )
        self.assertEqual(
            guidance.applied_skills,
            ["qa-test-design-core", "qa-mobile-app", "qa-commerce-transaction"],
        )
        self.assertEqual(
            guidance.display_names,
            {
                "qa-test-design-core": "测试设计核心",
                "qa-mobile-app": "移动端交互专精",
                "qa-commerce-transaction": "交易与状态机专精",
            },
        )
        self.assertIn("### 技能：测试设计核心（qa-test-design-core）", guidance.analysis_rules)
        self.assertIn("等价类划分", guidance.analysis_rules)
        self.assertIn("对齐测试点", guidance.case_rules)
        self.assertNotIn("## 参考资料", guidance.case_rules)
        self.assertNotIn("触发与组合策略", guidance.analysis_rules)
        self.assertEqual(load_skill_guidance(["qa-suite-review", "qa-test-report"]).applied_skills, [])
        self.assertEqual(load_skill_guidance([]).applied_skills, [])
        self.assertEqual(load_skill_guidance(None).analysis_rules, "")
        self.assertEqual(
            load_skill_guidance(["qa-test-design-core", "qa-mobile-app"], max_skills=1).applied_skills,
            ["qa-test-design-core"],
        )

    def test_guidance_respects_generation_stage_only_sections_and_budget(self):
        guidance = load_skill_guidance(
            ["qa-test-design-core", "qa-mobile-app", "qa-defect-patterns"]
        )
        self.assertEqual(
            guidance.applied_skills,
            ["qa-test-design-core", "qa-mobile-app", "qa-defect-patterns"],
        )
        # Generation-stage advice is only in case rules; anti-patterns are included there.
        self.assertIn("## 反模式与禁区", guidance.case_rules)
        self.assertNotIn("✗ 模糊预期", guidance.analysis_rules)
        # Analysis stage never leaks reference lists or trigger sections.
        self.assertNotIn("## 参考资料", guidance.analysis_rules)
        self.assertLessEqual(len(guidance.analysis_rules), 6000)
        self.assertLessEqual(len(guidance.case_rules), 6000)
        # The team escaped-bugs rules are injected for qa-defect-patterns.
        self.assertIn("EB-001", guidance.analysis_rules)
        self.assertIn("EB-002", guidance.analysis_rules)
        self.assertIn("EB-002", guidance.case_rules)
        self.assertIn("列表置顶帖在 Tab 切换后重复展示", guidance.analysis_rules)

        small = load_skill_guidance(
            ["qa-test-design-core", "qa-mobile-app"], max_chars_per_stage=500
        )
        self.assertLessEqual(len(small.analysis_rules), 500)
        self.assertLessEqual(len(small.case_rules), 500)
        self.assertEqual(small.applied_skills, ["qa-test-design-core", "qa-mobile-app"])


class SuiteAuditorTests(unittest.TestCase):
    def _problem_suite(self) -> SuiteModel:
        duplicate_a = _case(
            "TC-003",
            "TP-002",
            "券后金额边界计算校验",
            category="boundary",
            action="订单金额 100.00 元使用满 100 减 20 优惠券并提交",
            expected="订单应付金额变为 80.00 元，优惠明细显示 20.00 元",
            priority="P0",
        )
        duplicate_b = _case(
            "TC-004",
            "TP-002",
            "券后金额边界计算校验",
            category="negative",
            action="订单金额 100.00 元使用满 100 减 20 优惠券并提交",
            expected="订单应付金额变为 80.00 元，优惠明细显示 20.00 元",
            priority="P1",
        )
        cases = [
            _case(
                "TC-001",
                "TP-001",
                "新增活动提交成功",
                expected="点击提交后页面显示正常",
                assumptions=["假设活动名称最多 20 字"],
            ),
            _case(
                "TC-002",
                "TP-001",
                "新增活动取消二次确认",
                expected="点击取消后弹出「确定放弃编辑？」弹窗，点击「继续编辑」后表单内容保留",
                test_data=[],
            ),
            duplicate_a,
            duplicate_b,
        ]
        points = [_point("TP-001"), _point("TP-002"), _point("TP-003")]
        return _suite_with(cases, points, open_questions=[f"待确认问题 {i}" for i in range(1, 21)])

    def test_audit_reports_real_metrics_and_findings(self):
        suite = self._problem_suite()
        audit = audit_test_suite(suite)
        self.assertEqual(audit["point_count"], 3)
        self.assertEqual(audit["case_count"], 4)
        self.assertEqual(audit["question_count"], 20)
        self.assertEqual(len(audit["open_questions"]), 15)
        self.assertEqual(audit["priority_counts"], {"P0": 1, "P1": 3, "P2": 0, "P3": 0})
        self.assertEqual(audit["priority_ratios"]["P0"], 0.25)
        self.assertEqual(audit["category_counts"]["positive"], 2)
        self.assertEqual(audit["category_counts"]["boundary"], 1)
        self.assertEqual(audit["category_counts"]["negative"], 1)
        self.assertEqual(audit["vague_expectation_case_count"], 1)
        self.assertEqual(audit["vague_expectation_count"], 1)
        self.assertEqual(audit["vague_expectation_rate"], 0.25)
        self.assertEqual(audit["vague_expectations"][0]["case_id"], "TC-001")
        self.assertEqual(audit["vague_expectations"][0]["step_index"], 1)
        self.assertEqual(audit["vague_expectations"][0]["matched_phrase"], "显示正常")
        self.assertEqual(audit["duplicate_pair_count"], 1)
        self.assertEqual(audit["duplicate_pairs"][0]["case_ids"], ["TC-003", "TC-004"])
        self.assertEqual(audit["duplicate_clusters"], [["TC-003", "TC-004"]])
        self.assertEqual(audit["positive_only_point_ids"], ["TP-001"])
        self.assertEqual(audit["uncovered_point_ids"], ["TP-003"])
        self.assertEqual(audit["empty_test_data_count"], 1)
        self.assertEqual(audit["empty_test_data_rate"], 0.25)
        self.assertEqual(audit["assumption_case_count"], 1)
        self.assertEqual(audit["assumption_case_rate"], 0.25)
        self.assertEqual(audit["priority_health"]["status"], "ok")
        self.assertGreaterEqual(audit["quality_score"], 0)
        self.assertLessEqual(audit["quality_score"], 100)
        codes = {finding["code"] for finding in audit["top_findings"]}
        self.assertIn("vague_expectations", codes)
        self.assertIn("duplicate_cases", codes)
        self.assertIn("positive_only_points", codes)
        self.assertIn("uncovered_points", codes)
        self.assertIn("empty_test_data", codes)
        self.assertNotIn("open_questions_without_assumptions", codes)

    def test_audit_detects_p0_anomalies(self):
        suite = make_suite()
        missing = audit_test_suite(suite)
        self.assertEqual(missing["priority_health"]["status"], "missing_p0")
        self.assertIn("priority_missing_p0", {f["code"] for f in missing["top_findings"]})

        bloated_cases = [
            _case(f"TC-00{i}", "TP-001", f"用例 {i}", priority="P0")
            for i in range(1, 5)
        ]
        bloated = audit_test_suite(_suite_with(bloated_cases, [make_suite().points[0]]))
        self.assertEqual(bloated["priority_ratios"]["P0"], 1.0)
        self.assertEqual(bloated["priority_health"]["status"], "smoke_bloat")
        self.assertIn("priority_smoke_bloat", {f["code"] for f in bloated["top_findings"]})
        self.assertLess(bloated["quality_score"], 100)

    def test_audit_flags_open_questions_without_assumptions_and_ignores_concrete_success(self):
        cases = [
            _case(
                "TC-001",
                "TP-001",
                "支付成功并跳转订单详情",
                category="positive",
                expected="支付成功并跳转订单详情页，订单状态变为「待发货」",
            ),
            _case(
                "TC-002",
                "TP-001",
                "支付后取消订单回滚",
                category="exception",
                priority="P0",
                expected="取消订单后库存回补 1 件，订单状态显示「已取消」",
            ),
        ]
        suite = _suite_with(cases, [make_suite().points[0]])
        audit = audit_test_suite(suite)
        self.assertEqual(audit["vague_expectation_count"], 0)
        self.assertEqual(audit["empty_test_data_rate"], 0.0)
        self.assertIn("open_questions_without_assumptions", {f["code"] for f in audit["top_findings"]})
        self.assertEqual(audit["assumption_case_count"], 0)

    def test_audit_tool_returns_json_and_handles_missing_suite(self):
        runtime = SimpleNamespace(state={"messages": []})
        message = audit_latest_suite.func(runtime=runtime)
        self.assertIn("当前会话尚未生成测试套件", message)

        with tempfile.TemporaryDirectory() as directory:
            store = DocumentStore(directory)
            suite = self._problem_suite()
            store.save_suite(suite)
            tool_message = ToolMessage(
                content="ok",
                tool_call_id="call_1",
                artifact={"type": "test_case_suite", "suite_id": suite.suite_id},
            )
            runtime_with_suite = SimpleNamespace(state={"messages": [HumanMessage("生成用例"), tool_message]})
            with patch("case_agent.tools.store", store):
                payload = json.loads(audit_latest_suite.func(runtime=runtime_with_suite))
                explicit = json.loads(
                    audit_latest_suite.func(runtime=runtime, suite_id=suite.suite_id)
                )
                invalid = audit_latest_suite.func(runtime=runtime, suite_id="suite_missing")
        self.assertEqual(payload["suite_id"], suite.suite_id)
        self.assertEqual(payload["quality_score"], audit_test_suite(suite)["quality_score"])
        self.assertEqual(payload["positive_only_point_ids"], ["TP-001"])
        self.assertEqual(payload["uncovered_point_ids"], ["TP-003"])
        self.assertEqual(len(payload["vague_examples"]), 1)
        self.assertEqual(explicit["case_count"], 4)
        self.assertTrue(invalid.startswith("无法读取测试套件"))


class FakeInvokeWithSkills:
    def __init__(self):
        self.system_prompts: list[str] = []

    async def __call__(self, schema, messages):
        self.system_prompts.append(messages[0][1])
        if schema is Analysis:
            return Analysis.model_validate(
                {
                    "points": [
                        {
                            "title": "失败锁定",
                            "business_rule": "连续五次密码错误后锁定账户 30 分钟",
                            "scenario": "验证连续失败后的账户状态",
                            "source_ids": [1],
                        }
                    ],
                    "open_questions": [],
                }
            )
        payload = json.loads(messages[1][1])
        return CaseBatch.model_validate(
            {
                "cases": [
                    {
                        "point_id": payload["points"][0]["id"],
                        "title": "验证失败锁定",
                        "priority": "P1",
                        "category": "negative",
                        "preconditions": ["测试账户可用"],
                        "test_data": ["错误密码"],
                        "steps": [
                            {
                                "action": "连续输入错误密码",
                                "expected_result": "第 5 次提交后提示账户锁定 30 分钟，登录按钮不可点击",
                            }
                        ],
                        "assumptions": [],
                    }
                ]
            }
        )


class GeneratorSkillInjectionTests(unittest.TestCase):
    source = ParsedDocument(
        filename="登录需求.md",
        markdown="# 登录需求\n连续五次密码错误后锁定账户 30 分钟。",
    )

    def test_generate_suite_injects_guidance_and_records_applied_skills(self):
        guidance = load_skill_guidance(["qa-test-design-core", "qa-mobile-app"])
        invoke = FakeInvokeWithSkills()
        suite = asyncio.run(
            generate_suite(
                self.source,
                make_metadata(),
                suite_id="suite_" + "c" * 32,
                model_id="deepseek-chat",
                invoke=invoke,
                skill_guidance=guidance,
            )
        )
        self.assertEqual(suite.applied_skills, ["qa-test-design-core", "qa-mobile-app"])
        analysis_prompt, case_prompt = invoke.system_prompts
        self.assertIn("已启用的可信 QA 技能规范｜分析阶段", analysis_prompt)
        self.assertIn("等价类划分", analysis_prompt)
        self.assertNotIn("已启用的可信 QA 技能规范｜生成阶段", analysis_prompt)
        self.assertIn("已启用的可信 QA 技能规范｜生成阶段", case_prompt)
        self.assertIn("对齐测试点", case_prompt)
        self.assertNotIn("等价类划分", case_prompt)

    def test_without_guidance_behaves_as_before_and_old_suite_json_loads(self):
        invoke = FakeInvokeWithSkills()
        suite = asyncio.run(
            generate_suite(
                self.source,
                make_metadata(),
                suite_id="suite_" + "d" * 32,
                model_id="deepseek-chat",
                invoke=invoke,
            )
        )
        self.assertEqual(suite.applied_skills, [])
        self.assertNotIn("已启用的可信 QA 技能规范｜分析阶段", invoke.system_prompts[0])
        self.assertNotIn("已启用的可信 QA 技能规范｜生成阶段", invoke.system_prompts[0])
        old_payload = make_suite().model_dump(exclude={"applied_skills"})
        self.assertEqual(SuiteModel.model_validate(old_payload).applied_skills, [])

    def test_summary_mentions_applied_skills_only_when_present(self):
        plain = _summary(make_suite())
        self.assertNotIn("生效技能", plain)
        with_skills = make_suite().model_copy(
            update={"applied_skills": ["qa-test-design-core", "qa-mobile-app"]}
        )
        summary = _summary(with_skills)
        self.assertIn("生效技能：测试设计核心、移动端交互专精", summary)


class SkillTraceToolTests(unittest.TestCase):
    def test_generate_tool_records_skill_activity_and_passes_guidance(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                _, content = store.read_source(metadata["document_id"])
                from case_agent.services.parser import DocumentParser

                cache_key = DocumentParser().cache_key(metadata["filename"], content)
                store.save_parsed_markdown(metadata["document_id"], "# 登录需求", cache_key)
                suite = make_suite(metadata["document_id"]).model_copy(
                    update={"applied_skills": ["qa-test-design-core", "qa-mobile-app"]}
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
                events = []
                with (
                    patch("case_agent.tools.store", store),
                    patch("case_agent.tools.get_stream_writer", return_value=events.append),
                    patch(
                        "case_agent.tools.generate_suite",
                        new=AsyncMock(return_value=suite),
                    ) as mocked,
                ):
                    content_text, artifact = await generate_test_cases.coroutine(
                        tool_call_id="call_skills",
                        runtime=runtime,
                        focus="",
                        locale="zh",
                        skill_names=["qa-test-design-core", "qa-mobile-app", "not-a-skill"],
                    )
                mocked_generator = mocked.await_args.kwargs["skill_guidance"]
                self.assertEqual(
                    mocked_generator.applied_skills,
                    ["qa-test-design-core", "qa-mobile-app"],
                )
                self.assertIn("生效技能：测试设计核心、移动端交互专精", content_text)
                self.assertEqual(
                    artifact["applied_skills"],
                    ["qa-test-design-core", "qa-mobile-app"],
                )
                skill_events = [
                    event
                    for event in events
                    if event.get("type") == "activity_event" and event.get("item_id") == "skills"
                ]
                self.assertEqual(len(skill_events), 1)
                skill_event = skill_events[0]
                self.assertEqual(skill_event["kind"], "thinking")
                self.assertEqual(skill_event["status"], "done")
                self.assertEqual(skill_event["title"], "已加载 QA 技能（2 个）")
                self.assertEqual(skill_event["detail"], "测试设计核心、移动端交互专精")
                self.assertEqual(skill_event["badge"], {"text": "技能增强", "tone": "added"})
                timeline = artifact["timeline"]
                self.assertIn("skills", [item["item_id"] for item in timeline])

        asyncio.run(run())

    def test_generate_tool_without_valid_skills_has_no_skill_activity(self):
        async def run():
            with tempfile.TemporaryDirectory() as directory:
                store = DocumentStore(directory)
                metadata = store.save_document("登录需求.md", "# 登录需求".encode())
                _, content = store.read_source(metadata["document_id"])
                from case_agent.services.parser import DocumentParser

                cache_key = DocumentParser().cache_key(metadata["filename"], content)
                store.save_parsed_markdown(metadata["document_id"], "# 登录需求", cache_key)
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
                    ) as mocked,
                ):
                    await generate_test_cases.coroutine(
                        tool_call_id="call_noskill",
                        runtime=runtime,
                        focus="",
                        locale="zh",
                        skill_names=["qa-suite-review", "bad name"],
                    )
                guidance = mocked.await_args.kwargs["skill_guidance"]
                self.assertEqual(guidance.applied_skills, [])
                self.assertEqual(
                    [
                        event
                        for event in events
                        if event.get("type") == "activity_event" and event.get("item_id") == "skills"
                    ],
                    [],
                )

        asyncio.run(run())


class ReloadEditedSkillsMiddlewareTests(unittest.TestCase):
    def setUp(self):
        self.middleware = ReloadEditedSkillsMiddleware()

    def test_resets_after_successful_team_skill_edit_in_current_run(self):
        state = {
            "messages": [
                HumanMessage("把这个问题沉淀到团队避坑库"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_edit",
                            "name": "edit_file",
                            "args": {
                                "file_path": "/skills/team/qa-defect-patterns/references/escaped-bugs.md",
                                "old_string": "a",
                                "new_string": "b",
                            },
                        }
                    ],
                ),
                ToolMessage(content="Updated file", tool_call_id="call_edit", status="success"),
            ]
        }
        self.assertEqual(self.middleware.after_agent(state, None), {"skills_metadata": None})

    def test_ignores_builtin_edits_failed_edits_and_previous_turns(self):
        edit_call = [
            {
                "id": "call_edit",
                "name": "write_file",
                "args": {"file_path": "/skills/builtin/qa-test-design-core/SKILL.md"},
            }
        ]
        builtin_state = {
            "messages": [
                HumanMessage("改内置技能"),
                AIMessage(content="", tool_calls=edit_call),
                ToolMessage(content="ok", tool_call_id="call_edit", status="success"),
            ]
        }
        self.assertIsNone(self.middleware.after_agent(builtin_state, None))

        failed_state = {
            "messages": [
                HumanMessage("沉淀规则"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_edit",
                            "name": "edit_file",
                            "args": {"file_path": "/skills/team/qa-defect-patterns/references/escaped-bugs.md"},
                        }
                    ],
                ),
                ToolMessage(content="Permission denied", tool_call_id="call_edit", status="error"),
            ]
        }
        self.assertIsNone(self.middleware.after_agent(failed_state, None))

        previous_turn_state = {
            "messages": [
                HumanMessage("上一轮沉淀"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_old",
                            "name": "write_file",
                            "args": {"file_path": "/skills/team/qa-defect-patterns/references/escaped-bugs.md"},
                        }
                    ],
                ),
                ToolMessage(content="ok", tool_call_id="call_old", status="success"),
                HumanMessage("这一轮只聊天"),
                AIMessage(content="好的"),
            ]
        }
        self.assertIsNone(self.middleware.after_agent(previous_turn_state, None))

    def test_pinned_skill_message_does_not_hide_current_run_edit(self):
        state = {
            "messages": [
                HumanMessage("把线上问题沉淀一下"),
                HumanMessage(
                    content='<skill name="qa-defect-patterns">...</skill>',
                    additional_kwargs={"lc_source": "pinned_skill"},
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_edit",
                            "name": "edit_file",
                            "args": {
                                "file_path": "/skills/team/qa-defect-patterns/references/escaped-bugs.md",
                                "old_string": "x",
                                "new_string": "y",
                            },
                        }
                    ],
                ),
                ToolMessage(content="Updated file", tool_call_id="call_edit", status="success"),
            ]
        }
        self.assertEqual(self.middleware.after_agent(state, None), {"skills_metadata": None})


class AgentAndApiSkillTests(unittest.TestCase):
    def test_agent_compiles_with_expected_permission_order(self):
        self.assertIsNotNone(agent_module.agent)
        self.assertIn("skills_metadata", agent_module.agent.channels)
        self.assertIn("pinned_skills", agent_module.agent.channels)
        self.assertEqual(len(agent_module.permissions), 3)
        self.assertEqual(agent_module.permissions[0].paths, ["/skills/builtin/**"])
        self.assertEqual(agent_module.permissions[0].operations, ["write"])
        self.assertEqual(agent_module.permissions[0].mode, "deny")
        self.assertEqual(agent_module.permissions[1].paths, ["/skills/team/**"])
        self.assertEqual(agent_module.permissions[1].operations, ["write"])
        self.assertEqual(agent_module.permissions[1].mode, "interrupt")
        self.assertEqual(agent_module.permissions[2].paths, ["/**"])
        self.assertEqual(agent_module.permissions[2].mode, "deny")

        from deepagents.middleware.filesystem import _check_fs_permission

        rules = agent_module.permissions
        self.assertEqual(
            _check_fs_permission(rules, "write", "/skills/builtin/qa-test-design-core/SKILL.md"),
            "deny",
        )
        self.assertEqual(
            _check_fs_permission(rules, "write", "/skills/team/qa-defect-patterns/SKILL.md"),
            "interrupt",
        )
        self.assertEqual(_check_fs_permission(rules, "write", "/notes.txt"), "deny")
        self.assertEqual(
            _check_fs_permission(rules, "read", "/skills/team/qa-defect-patterns/SKILL.md"),
            "allow",
        )

    def test_agent_tools_node_excludes_gated_audit_tool_and_has_write_tools(self):
        tool_names = set(agent_module.agent.nodes["tools"].bound._tools_by_name)
        self.assertIn("read_file", tool_names)
        self.assertIn("write_file", tool_names)
        self.assertIn("edit_file", tool_names)
        self.assertIn("generate_test_cases", tool_names)
        self.assertIn("answer_document_question", tool_names)
        self.assertNotIn("audit_latest_suite", tool_names)

    def test_skills_endpoint_returns_metadata(self):
        client = TestClient(app)
        try:
            response = client.get("/skills")
        finally:
            client.close()
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["skills"]), 8)
        names = {skill["name"] for skill in payload["skills"]}
        self.assertEqual(names, EXPECTED_BUILTIN | EXPECTED_TEAM)
        review = next(skill for skill in payload["skills"] if skill["name"] == "qa-suite-review")
        self.assertEqual(review["include_tools"], ["audit_latest_suite"])


if __name__ == "__main__":
    unittest.main()