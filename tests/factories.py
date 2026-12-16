from case_agent.schemas import (
    DocumentMetadata,
    Step,
    TestCase,
    TestPoint,
    TestSuite,
)


def make_metadata(document_id: str = "doc_" + "a" * 32) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=document_id,
        filename="登录需求.md",
        size=123,
        created_at="2026-12-12T00:00:00+00:00",
    )


def make_suite(document_id: str = "doc_" + "a" * 32) -> TestSuite:
    point = TestPoint(
        id="TP-001",
        title="连续失败锁定",
        business_rule="连续五次密码错误后锁定账户 30 分钟",
        scenario="验证第五次失败及锁定期登录",
        source_excerpt="连续五次密码错误后锁定账户 30 分钟。",
        source_chunk=1,
    )
    case = TestCase(
        id="TC-001",
        point_id="TP-001",
        title="第五次密码错误触发锁定",
        priority="P1",
        category="negative",
        preconditions=["账户已注册且未锁定"],
        test_data=["正确用户名", "连续 5 次错误密码"],
        steps=[
            Step(
                action="连续 5 次输入错误密码并提交",
                expected_result="第 5 次提交后提示账户锁定 30 分钟",
            )
        ],
        assumptions=[],
    )
    return TestSuite(
        suite_id="suite_" + "b" * 32,
        title="登录需求.md",
        document=make_metadata(document_id),
        model_id="deepseek-chat",
        locale="zh",
        focus="异常流程",
        generated_at="2026-12-12T00:00:00+00:00",
        points=[point],
        cases=[case],
        open_questions=["锁定期间是否允许找回密码？"],
    )
