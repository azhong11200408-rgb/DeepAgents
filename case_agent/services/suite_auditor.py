"""Deterministic static quality audit for generated test suites."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from case_agent.schemas import TestCase, TestSuite

PRIORITIES = ("P0", "P1", "P2", "P3")
CATEGORIES = (
    "positive",
    "negative",
    "boundary",
    "permission",
    "exception",
    "state_transition",
)

# Longest phrases first so "操作成功" is reported instead of "成功".
VAGUE_PHRASES = tuple(
    sorted(
        (
            "符合预期",
            "操作成功",
            "正常展示",
            "正常显示",
            "显示正常",
            "展示正常",
            "正确显示",
            "展示正确",
            "显示正确",
            "功能正常",
            "结果正确",
            "无异常",
            "无报错",
            "成功",
        ),
        key=len,
        reverse=True,
    )
)
VAGUE_SHORT_LENGTH = 14
VAGUE_RESIDUAL_MIN = 5
_PUNCTUATION_PATTERN = re.compile(r"[\s，。、；：！？,.;:!?（）()\[\]【】「」“”\"'—\-…~～《》<>/\\]+")
_WORD_PATTERN = re.compile(r"[a-z0-9_]+")

DUPLICATE_SIMILARITY_THRESHOLD = 0.78
MAX_OPEN_QUESTIONS = 15
MAX_VAGUE_RECORDS = 30
MAX_DUPLICATE_PAIRS = 30
P0_SMOKE_BLOAT_RATIO = 0.35
P0_TARGET_MIN_RATIO = 0.10

_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


def _ratio(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(part / total, 4)


def _detect_vague_phrase(expected_result: str) -> str | None:
    compact = re.sub(r"\s+", "", expected_result.strip())
    if not compact:
        return None
    matched = next((phrase for phrase in VAGUE_PHRASES if phrase in compact), None)
    if matched is None:
        return None
    if len(compact) <= VAGUE_SHORT_LENGTH:
        return matched
    residual = compact
    for phrase in VAGUE_PHRASES:
        residual = residual.replace(phrase, "")
    residual = _PUNCTUATION_PATTERN.sub("", residual)
    if len(residual) < VAGUE_RESIDUAL_MIN:
        return matched
    return None


def _token_set(case: TestCase) -> set[str]:
    pieces = [case.title]
    for step in case.steps:
        pieces.append(step.action)
        pieces.append(step.expected_result)
    text = " ".join(pieces).lower()
    tokens = {char for char in text if char.isalnum()}
    tokens.update(_WORD_PATTERN.findall(text))
    return tokens


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _duplicate_clusters(pairs: list[dict[str, Any]]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for pair in pairs:
        ids = pair["case_ids"]
        union(ids[0], ids[1])
    groups: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    clusters = [sorted(members) for members in groups.values() if len(members) > 1]
    clusters.sort()
    return clusters


def _priority_health(priority_counts: dict[str, int], p0_ratio: float) -> dict[str, Any]:
    if priority_counts["P0"] == 0:
        return {
            "status": "missing_p0",
            "p0_ratio": p0_ratio,
            "message": "缺少核心冒烟用例：P0 用例数为 0，请从核心主链路补充 P0。",
        }
    if p0_ratio > P0_SMOKE_BLOAT_RATIO:
        return {
            "status": "smoke_bloat",
            "p0_ratio": p0_ratio,
            "message": f"冒烟集膨胀风险：P0 占比 {p0_ratio:.1%} 超过 35%，请复核定级并下调非阻断项。",
        }
    if p0_ratio < P0_TARGET_MIN_RATIO:
        return {
            "status": "ok",
            "p0_ratio": p0_ratio,
            "message": f"P0 占比 {p0_ratio:.1%} 低于 10% 目标区间，请确认核心主链路是否缺少 P0。",
        }
    return {
        "status": "ok",
        "p0_ratio": p0_ratio,
        "message": "P0 占比处于 10%–30% 目标区间。",
    }


def audit_test_suite(suite: TestSuite) -> dict[str, Any]:
    """Return deterministic hard metrics, distributions and findings for a suite."""

    case_count = len(suite.cases)
    point_count = len(suite.points)

    priority_counts = {priority: 0 for priority in PRIORITIES}
    category_counts = {category: 0 for category in CATEGORIES}
    cases_by_point: dict[str, list[TestCase]] = defaultdict(list)
    for case in suite.cases:
        priority_counts[case.priority] += 1
        category_counts[case.category] = category_counts.get(case.category, 0) + 1
        cases_by_point[case.point_id].append(case)

    priority_ratios = {priority: _ratio(count, case_count) for priority, count in priority_counts.items()}
    category_ratios = {category: _ratio(count, case_count) for category, count in category_counts.items()}
    priority_health = _priority_health(priority_counts, priority_ratios["P0"])

    # --- vague expectations -------------------------------------------------
    vague_records: list[dict[str, Any]] = []
    vague_case_ids: set[str] = set()
    for case in suite.cases:
        for step_index, step in enumerate(case.steps, start=1):
            phrase = _detect_vague_phrase(step.expected_result)
            if phrase is None:
                continue
            vague_case_ids.add(case.id)
            obvious_result = step.expected_result.strip()
            if len(obvious_result) > 160:
                obvious_result = obvious_result[:157] + "…"
            vague_records.append(
                {
                    "case_id": case.id,
                    "step_index": step_index,
                    "text": obvious_result,
                    "matched_phrase": phrase,
                }
            )
    vague_case_count = len(vague_case_ids)
    vague_expectation_rate = _ratio(vague_case_count, case_count)

    # --- duplicate / redundant clusters ------------------------------------
    duplicate_pairs: list[dict[str, Any]] = []
    token_cache: dict[str, set[str]] = {}
    for point_id in sorted(cases_by_point):
        group = cases_by_point[point_id]
        for left_index in range(len(group)):
            left_case = group[left_index]
            left_tokens = token_cache.setdefault(left_case.id, _token_set(left_case))
            for right_index in range(left_index + 1, len(group)):
                right_case = group[right_index]
                right_tokens = token_cache.setdefault(right_case.id, _token_set(right_case))
                similarity = _jaccard(left_tokens, right_tokens)
                if similarity >= DUPLICATE_SIMILARITY_THRESHOLD:
                    duplicate_pairs.append(
                        {
                            "point_id": point_id,
                            "case_ids": [left_case.id, right_case.id],
                            "similarity": round(similarity, 3),
                        }
                    )
    duplicate_pairs.sort(key=lambda item: (-item["similarity"], item["case_ids"]))
    duplicate_pair_count = len(duplicate_pairs)
    duplicate_clusters = _duplicate_clusters(duplicate_pairs)

    # --- single-category coverage gaps -------------------------------------
    positive_only_point_ids: list[str] = []
    uncovered_point_ids: list[str] = []
    for point in suite.points:
        point_cases = cases_by_point.get(point.id, [])
        if not point_cases:
            uncovered_point_ids.append(point.id)
            continue
        categories = {case.category for case in point_cases}
        if categories == {"positive"}:
            positive_only_point_ids.append(point.id)

    # --- data quality -------------------------------------------------------
    empty_test_data_count = sum(1 for case in suite.cases if not case.test_data)
    empty_test_data_rate = _ratio(empty_test_data_count, case_count)
    assumption_case_count = sum(1 for case in suite.cases if case.assumptions)
    assumption_case_rate = _ratio(assumption_case_count, case_count)

    # --- deterministic quality score (0-100) --------------------------------
    score = 100
    if vague_case_count:
        score -= min(25, vague_case_count * 4)
    if duplicate_pair_count:
        score -= min(15, duplicate_pair_count * 5)
    if positive_only_point_ids:
        score -= min(15, len(positive_only_point_ids) * 3)
    if uncovered_point_ids:
        score -= min(15, len(uncovered_point_ids) * 5)
    if empty_test_data_count:
        score -= min(10, round(empty_test_data_rate * 10))
    if priority_health["status"] == "missing_p0":
        score -= 8
    elif priority_health["status"] == "smoke_bloat":
        score -= 6
    elif priority_ratios["P0"] < P0_TARGET_MIN_RATIO:
        score -= 2
    if suite.open_questions and assumption_case_count == 0:
        score -= 5
    quality_score = max(0, min(100, int(round(score))))

    # --- findings -----------------------------------------------------------
    findings: list[dict[str, str]] = []

    def add_finding(code: str, severity: str, message: str) -> None:
        findings.append({"code": code, "severity": severity, "message": message})

    if vague_case_count:
        sample_ids = "、".join(sorted(vague_case_ids)[:6])
        severity = "high" if vague_expectation_rate >= 0.2 else "medium"
        add_finding(
            "vague_expectations",
            severity,
            f"模糊预期：{vague_case_count} 条用例（占 {vague_expectation_rate:.1%}）存在缺乏可观测断言的预期，"
            f"如 {sample_ids}，共 {len(vague_records)} 处步骤命中。",
        )
    if duplicate_pair_count:
        samples = "、".join(f"{'/'.join(pair['case_ids'])}（{pair['similarity']}）" for pair in duplicate_pairs[:4])
        add_finding(
            "duplicate_cases",
            "medium",
            f"疑似重复用例：{duplicate_pair_count} 对，如 {samples}；建议按等价类去重合并。",
        )
    if positive_only_point_ids:
        add_finding(
            "positive_only_points",
            "high" if len(positive_only_point_ids) >= 2 else "medium",
            f"单点覆盖缺口：{len(positive_only_point_ids)} 个测试点仅有 positive 用例，"
            f"缺少 boundary/negative/exception/permission/state_transition：{'、'.join(positive_only_point_ids[:12])}。",
        )
    if uncovered_point_ids:
        add_finding(
            "uncovered_points",
            "high",
            f"测试点无任何用例覆盖：{'、'.join(uncovered_point_ids[:12])}。",
        )
    if priority_health["status"] != "ok":
        severity = "high" if priority_health["status"] == "missing_p0" else "medium"
        add_finding(f"priority_{priority_health['status']}", severity, priority_health["message"])
    elif priority_ratios["P0"] < P0_TARGET_MIN_RATIO:
        add_finding("priority_low_p0", "low", priority_health["message"])
    if empty_test_data_count:
        severity = "medium" if empty_test_data_rate >= 0.3 else "low"
        add_finding(
            "empty_test_data",
            severity,
            f"空测试数据：{empty_test_data_count} 条用例（占 {empty_test_data_rate:.1%}）未填写 test_data，"
            "边界与金额类场景将难以复核。",
        )
    if suite.open_questions and assumption_case_count == 0:
        add_finding(
            "open_questions_without_assumptions",
            "medium",
            f"存在 {len(suite.open_questions)} 个待澄清问题，但无用例在 assumptions 中标注假设。",
        )
    findings.sort(key=lambda item: _SEVERITY_ORDER.get(item["severity"], 9))

    return {
        "suite_id": suite.suite_id,
        "title": suite.title,
        "generated_at": suite.generated_at,
        "applied_skills": list(suite.applied_skills),
        "point_count": point_count,
        "case_count": case_count,
        "question_count": len(suite.open_questions),
        "priority_counts": priority_counts,
        "priority_ratios": priority_ratios,
        "category_counts": category_counts,
        "category_ratios": category_ratios,
        "open_questions": list(suite.open_questions[:MAX_OPEN_QUESTIONS]),
        "vague_expectation_case_count": vague_case_count,
        "vague_expectation_count": len(vague_records),
        "vague_expectation_rate": vague_expectation_rate,
        "vague_expectations": vague_records[:MAX_VAGUE_RECORDS],
        "duplicate_pair_count": duplicate_pair_count,
        "duplicate_pairs": duplicate_pairs[:MAX_DUPLICATE_PAIRS],
        "duplicate_clusters": duplicate_clusters,
        "positive_only_point_ids": positive_only_point_ids,
        "uncovered_point_ids": uncovered_point_ids,
        "priority_health": priority_health,
        "empty_test_data_count": empty_test_data_count,
        "empty_test_data_rate": empty_test_data_rate,
        "assumption_case_count": assumption_case_count,
        "assumption_case_rate": assumption_case_rate,
        "quality_score": quality_score,
        "top_findings": findings[:12],
    }