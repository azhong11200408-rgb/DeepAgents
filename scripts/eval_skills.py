"""Compare QA skill impact on test-case generation quality.

Standalone CLI (no extra dependencies)::

    .venv\\Scripts\\python.exe scripts\\eval_skills.py --doc path\\to\\req.md
    .venv\\Scripts\\python.exe scripts\\eval_skills.py --doc req.pdf --skills qa-test-design-core,qa-mobile-app --focus "登录与支付"
    .venv\\Scripts\\python.exe scripts\\eval_skills.py --doc req.md --dry-run

Runs ``generate_suite`` twice — once without skills and once with the requested
skills — then audits each suite with ``audit_test_suite`` and prints a Markdown
comparison table.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow running as a plain script from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from case_agent.services.generator import generate_suite  # noqa: E402
from case_agent.services.parser import DocumentParser  # noqa: E402
from case_agent.services.skills_loader import (  # noqa: E402
    list_available_skills,
    load_skill_guidance,
)
from case_agent.services.suite_auditor import audit_test_suite  # noqa: E402
from case_agent.schemas import DocumentMetadata  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估 QA Skills 对测试用例生成质量的影响")
    parser.add_argument("--doc", required=True, help="需求文档路径（.md/.txt/.pdf/.docx）")
    parser.add_argument(
        "--skills",
        default="qa-test-design-core",
        help="启用的技能名，逗号分隔；传空字符串表示只跑基线（不启用技能）",
    )
    parser.add_argument("--focus", default="", help="生成侧重点（可选）")
    parser.add_argument("--model", default="", help="覆盖 DEEPSEEK_MODEL（可选）")
    parser.add_argument("--locale", choices=["zh", "en"], default="zh", help="用例输出语言")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印执行计划与可用技能列表，不调用模型",
    )
    return parser.parse_args(argv)


def _split_skills(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


async def _run_once(
    *,
    parsed,
    metadata: DocumentMetadata,
    skills: list[str],
    focus: str,
    locale: str,
    model_id: str,
) -> tuple[dict, dict]:
    guidance = load_skill_guidance(skills)
    started = time.perf_counter()
    suite = await generate_suite(
        parsed,
        metadata,
        suite_id="eval-skills" if skills else "eval-baseline",
        model_id=model_id,
        locale=locale,
        focus=focus,
        skill_guidance=guidance if skills else None,
    )
    elapsed = time.perf_counter() - started
    audit = audit_test_suite(suite)
    applied = list(guidance.applied_skills) if skills else []
    row = {
        "label": "、".join(applied) if applied else ("无 Skill" if not skills else f"技能未生效（请求：{'、'.join(skills)}）"),
        "case_count": len(suite.cases),
        "elapsed_s": elapsed,
        "quality_score": audit["quality_score"],
        "vague_rate": audit["vague_expectation_rate"],
        "duplicate_pairs": audit["duplicate_pair_count"],
        "positive_only": len(audit["positive_only_point_ids"]),
        "questions": len(suite.open_questions),
    }
    return row, audit


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _table(rows: list[dict]) -> str:
    headers = [
        "配置",
        "用例数",
        "耗时(s)",
        "综合质量分",
        "模糊预期率",
        "重复用例对数",
        "单点缺口数",
        "待澄清问题数",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["label"],
                    str(row["case_count"]),
                    f"{row['elapsed_s']:.1f}",
                    str(row["quality_score"]),
                    _percent(row["vague_rate"]),
                    str(row["duplicate_pairs"]),
                    str(row["positive_only"]),
                    str(row["questions"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


async def _main(args: argparse.Namespace) -> int:
    skills = _split_skills(args.skills)
    available = {item["name"] for item in list_available_skills()}
    unknown = [name for name in skills if name not in available]
    if unknown:
        print(f"⚠️ 未知技能：{'、'.join(unknown)}；可用技能：{'、'.join(sorted(available))}")

    document_path = Path(args.doc)
    if not document_path.is_file():
        print(f"❌ 文档不存在：{document_path}")
        return 2

    if args.dry_run:
        print("## 执行计划（dry-run，不调用模型）")
        print(f"- 文档：{document_path}")
        print(f"- 侧重：{args.focus or '（无）'}")
        print(f"- 输出语言：{args.locale}")
        print(f"- 对比组：无 Skill  vs  启用技能 {skills or '（空）'}")
        print(f"- 可用技能：{'、'.join(sorted(available)) or '（未扫描到技能）'}")
        return 0

    import os

    if args.model:
        os.environ["DEEPSEEK_MODEL"] = args.model
    model_id = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    content = document_path.read_bytes()
    print(f"正在解析文档：{document_path.name}")
    parsed = await DocumentParser().convert(document_path.name, content)
    metadata = DocumentMetadata(
        document_id="eval-skills",
        filename=document_path.name,
        size=len(content),
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    rows: list[dict] = []
    print("▶ 运行基线（无 Skill）…")
    row, _ = await _run_once(
        parsed=parsed, metadata=metadata, skills=[], focus=args.focus, locale=args.locale, model_id=model_id
    )
    rows.append(row)
    if skills:
        print(f"▶ 运行实验组（启用：{'、'.join(skills)}）…")
        row, _ = await _run_once(
            parsed=parsed, metadata=metadata, skills=skills, focus=args.focus, locale=args.locale, model_id=model_id
        )
        rows.append(row)

    print("\n## QA Skills 效果对比\n")
    print(_table(rows))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
