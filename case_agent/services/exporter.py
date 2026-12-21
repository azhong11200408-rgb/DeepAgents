"""Markdown, Excel and native XMind exports for a generated test suite."""

from __future__ import annotations

import io
import json
import uuid
import zipfile

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from case_agent.schemas import TestSuite


def _md(value: object) -> str:
    return str(value or "").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


# 统一的测试类型中文标签：xlsx / markdown / xmind 共用
CATEGORY_LABELS = {
    "positive": "正向",
    "negative": "反向",
    "boundary": "边界",
    "permission": "权限",
    "exception": "异常",
    "state_transition": "状态转换",
}


def category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category)


def suite_to_markdown(suite: TestSuite) -> str:
    lines = [
        f"# {suite.title} - 测试用例",
        "",
        f"- 测试点：{len(suite.points)}",
        f"- 测试用例：{len(suite.cases)}",
        f"- 待澄清问题：{len(suite.open_questions)}",
        f"- 生成时间：{suite.generated_at}",
    ]
    if suite.applied_skills:
        lines.append(f"- 生效技能：{'、'.join(suite.applied_skills)}")
    if suite.focus:
        lines.append(f"- 生成侧重点：{suite.focus}")
    lines.extend(["", "## 测试点", ""])
    for point in suite.points:
        lines.extend(
            [
                f"### {point.id} {point.title}",
                "",
                f"**业务规则：** {point.business_rule}",
                "",
                f"**测试场景：** {point.scenario}",
                "",
                f"**原文依据：** {point.source_excerpt}",
                "",
            ]
        )
    lines.extend(["## 测试用例", ""])
    for case in suite.cases:
        lines.extend(
            [
                f"### {case.id} {case.title}",
                "",
                f"- 所属测试点：{case.point_id}",
                f"- 优先级：{case.priority}",
                f"- 类型：{category_label(case.category)}",
                f"- 前置条件：{'；'.join(case.preconditions)}",
                f"- 测试数据：{'；'.join(case.test_data) if case.test_data else '无'}",
                "",
                "| 步骤 | 操作 | 预期结果 |",
                "| --- | --- | --- |",
            ]
        )
        for index, step in enumerate(case.steps, 1):
            lines.append(f"| {index} | {_md(step.action)} | {_md(step.expected_result)} |")
        if case.assumptions:
            lines.extend(["", f"**假设与待确认：** {'；'.join(case.assumptions)}"])
        lines.append("")
    lines.extend(["## 待澄清问题", ""])
    if suite.open_questions:
        lines.extend(f"- {question}" for question in suite.open_questions)
    else:
        lines.append("无")
    return "\n".join(lines).rstrip() + "\n"


def suite_to_xmind(suite: TestSuite) -> bytes:
    """Build an XMind Zen / 2024+ workbook using only the standard library."""
    category_labels = CATEGORY_LABELS
    priority_markers = {"P0": 1, "P1": 2, "P2": 3, "P3": 4}

    def topic(title: str, notes: str = "") -> dict:
        result = {
            "id": uuid.uuid4().hex,
            "class": "topic",
            "title": title,
        }
        if notes:
            result["notes"] = {"plain": {"content": notes}}
        return result

    def attach(parent: dict, children: list[dict]) -> None:
        if children:
            parent["children"] = {"attached": children}

    root = topic(f"{suite.title} - 测试套件")
    root["structureClass"] = "org.xmind.ui.logic.right"
    point_branches = []
    for point in suite.points:
        point_notes = (
            f"业务规则：{point.business_rule}\n"
            f"测试场景：{point.scenario}\n"
            f"原文依据：{point.source_excerpt}"
        )
        point_topic = topic(f"{point.id} {point.title}", point_notes)
        case_branches = []
        for case in suite.cases:
            if case.point_id != point.id:
                continue
            case_notes = (
                f"前置条件：{'；'.join(case.preconditions)}\n"
                f"测试数据：{'；'.join(case.test_data) if case.test_data else '无'}\n"
                f"假设与待确认：{'；'.join(case.assumptions) if case.assumptions else '无'}"
            )
            case_topic = topic(f"{case.id} {case.title}", case_notes)
            case_topic["markers"] = [
                {"markerId": f"priority-{priority_markers[case.priority]}"}
            ]
            case_topic["labels"] = [category_labels[case.category]]
            step_branches = []
            for index, step in enumerate(case.steps, 1):
                step_topic = topic(f"步骤 {index}：{step.action}")
                attach(step_topic, [topic(f"预期：{step.expected_result}")])
                step_branches.append(step_topic)
            attach(case_topic, step_branches)
            case_branches.append(case_topic)
        attach(point_topic, case_branches)
        point_branches.append(point_topic)

    if suite.open_questions:
        questions_topic = topic(f"待澄清问题（{len(suite.open_questions)}）")
        attach(questions_topic, [topic(question) for question in suite.open_questions])
        point_branches.append(questions_topic)
    attach(root, point_branches)

    files = {
        "content.json": [
            {
                "id": uuid.uuid4().hex,
                "class": "sheet",
                "title": "测试用例",
                "rootTopic": root,
            }
        ],
        "metadata.json": {
            "creator": {"name": "DeepAgents CaseAgent", "version": "1.0"}
        },
        "manifest.json": {
            "file-entries": {"content.json": {}, "metadata.json": {}}
        },
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as workbook:
        for filename, payload in files.items():
            workbook.writestr(
                filename,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            )
    return output.getvalue()


def _style_sheet(sheet, widths: dict[str, int]) -> None:
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2F6868")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for column, width in widths.items():
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def suite_to_xlsx(suite: TestSuite) -> bytes:
    workbook = Workbook()
    cases_sheet = workbook.active
    cases_sheet.title = "测试用例"
    cases_sheet.append(
        [
            "用例ID",
            "测试点ID",
            "标题",
            "优先级",
            "类型",
            "前置条件",
            "测试数据",
            "步骤与预期结果",
            "假设与待确认",
        ]
    )
    for case in suite.cases:
        steps = "\n".join(
            f"{index}. {step.action}\n预期：{step.expected_result}"
            for index, step in enumerate(case.steps, 1)
        )
        cases_sheet.append(
            [
                case.id,
                case.point_id,
                case.title,
                case.priority,
                category_label(case.category),
                "\n".join(case.preconditions),
                "\n".join(case.test_data),
                steps,
                "\n".join(case.assumptions),
            ]
        )
    _style_sheet(
        cases_sheet,
        {"A": 14, "B": 14, "C": 36, "D": 10, "E": 18, "F": 35, "G": 35, "H": 60, "I": 35},
    )

    points_sheet = workbook.create_sheet("测试点")
    points_sheet.append(["测试点ID", "标题", "业务规则", "测试场景", "原文依据", "文档分段"])
    for point in suite.points:
        points_sheet.append(
            [
                point.id,
                point.title,
                point.business_rule,
                point.scenario,
                point.source_excerpt,
                point.source_chunk,
            ]
        )
    _style_sheet(points_sheet, {"A": 14, "B": 34, "C": 50, "D": 50, "E": 70, "F": 12})

    questions_sheet = workbook.create_sheet("待澄清问题")
    questions_sheet.append(["序号", "问题"])
    for index, question in enumerate(suite.open_questions, 1):
        questions_sheet.append([index, question])
    _style_sheet(questions_sheet, {"A": 10, "B": 100})

    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()
