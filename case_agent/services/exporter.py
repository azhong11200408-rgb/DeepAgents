"""Markdown and Excel exports for a generated test suite."""

from __future__ import annotations

import io

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from case_agent.schemas import TestSuite


def _md(value: object) -> str:
    return str(value or "").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def suite_to_markdown(suite: TestSuite) -> str:
    lines = [
        f"# {suite.title} - 测试用例",
        "",
        f"- 测试点：{len(suite.points)}",
        f"- 测试用例：{len(suite.cases)}",
        f"- 待澄清问题：{len(suite.open_questions)}",
        f"- 生成时间：{suite.generated_at}",
    ]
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
                f"- 类型：{case.category}",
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
                case.category,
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
