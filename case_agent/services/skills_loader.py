"""Scan QA skill bundles and assemble trusted guidance for case generation.

Only the whitelisted rule sections (``分析阶段规则`` / ``生成阶段规则`` /
``反模式与禁区``) of registered generation skills are ever injected into the
LLM prompt. Skill names coming from the model are validated against the scanned
registry, so arbitrary paths can never be read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

SKILLS_ROOT = Path(__file__).resolve().parents[1] / "skills"
BUILTIN_SKILLS_DIR = SKILLS_ROOT / "builtin"
TEAM_SKILLS_DIR = SKILLS_ROOT / "team"

MAX_SKILLS = 3
MAX_CHARS_PER_STAGE = 6000
MAX_ESCAPED_BUGS_CHARS = 1600
GENERATION_EXCLUDED_STAGES = frozenset({"review", "report"})
DEFECT_PATTERNS_SKILL = "qa-defect-patterns"

_SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_SECTION_HEADING_PATTERN = re.compile(r"^##\s+(.+?)\s*$")
_TRUNCATE_SUFFIX = "\n…（内容过长已截断）"


@dataclass
class SkillGuidance:
    """Trusted, whitelisted skill guidance injected into a generation run."""

    applied_skills: list[str] = field(default_factory=list)
    display_names: dict[str, str] = field(default_factory=dict)
    analysis_rules: str = ""
    case_rules: str = ""


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str] | None:
    match = _FRONTMATTER_PATTERN.match(text)
    if not match:
        return None
    try:
        frontmatter = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        return None
    if not isinstance(frontmatter, dict):
        return None
    return frontmatter, text[match.end():]


def _parse_include_tools(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return value.split()
    return []


def _parse_skill_file(skill_file: Path, directory_name: str, source: str) -> dict[str, Any] | None:
    try:
        text = skill_file.read_text(encoding="utf-8")
    except OSError:
        return None
    parsed = _split_frontmatter(text)
    if parsed is None:
        return None
    frontmatter, _ = parsed
    name = frontmatter.get("name")
    description = frontmatter.get("description")
    if not isinstance(name, str) or name != directory_name:
        return None
    if not _SKILL_NAME_PATTERN.match(name):
        return None
    if not isinstance(description, str) or not description.strip():
        return None
    metadata = frontmatter.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    display_name = metadata.get("display_name")
    category = metadata.get("category")
    stage = metadata.get("stage")
    return {
        "name": name,
        "display_name": display_name.strip() if isinstance(display_name, str) and display_name.strip() else name,
        "description": description.strip(),
        "category": category.strip() if isinstance(category, str) and category.strip() else "domain",
        "stage": stage.strip() if isinstance(stage, str) and stage.strip() else "both",
        "source": source,
        "writable": source == "team",
        "include_tools": _parse_include_tools(metadata.get("include_tools")),
        "_path": str(skill_file),
    }


def _collect_skills(directory: Path, source: str, registry: dict[str, dict[str, Any]]) -> None:
    if not directory.is_dir():
        return
    for skill_dir in sorted(directory.iterdir(), key=lambda item: item.name):
        if not skill_dir.is_dir():
            continue
        skill_file = skill_dir / "SKILL.md"
        if not skill_file.is_file():
            continue
        parsed = _parse_skill_file(skill_file, skill_dir.name, source)
        if parsed is None:
            continue
        # Team skills with the same name override builtin ones in place.
        registry[parsed["name"]] = parsed


def _load_registry() -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {}
    _collect_skills(BUILTIN_SKILLS_DIR, "builtin", registry)
    _collect_skills(TEAM_SKILLS_DIR, "team", registry)
    return registry


def list_available_skills() -> list[dict[str, Any]]:
    """Return public metadata for all scanned skills (builtin first, team override)."""

    return [
        {key: value for key, value in entry.items() if not key.startswith("_")}
        for entry in _load_registry().values()
    ]


def get_skill_detail(name: str) -> dict[str, Any] | None:
    """Read-only detail of a registered skill: metadata, SKILL.md body and references.

    Only whitelisted registered names are accepted, so arbitrary paths can never be read.
    """
    if not isinstance(name, str):
        return None
    name = name.strip()
    if not _SKILL_NAME_PATTERN.match(name):
        return None
    entry = _load_registry().get(name)
    if entry is None:
        return None
    skill_path = Path(entry["_path"])
    try:
        text = skill_path.read_text(encoding="utf-8")
    except OSError:
        return None
    parsed = _split_frontmatter(text)
    content = parsed[1].strip() if parsed is not None else text.strip()
    references: list[dict[str, str]] = []
    references_dir = skill_path.parent / "references"
    if references_dir.is_dir():
        for reference in sorted(references_dir.iterdir(), key=lambda item: item.name):
            if not reference.is_file() or reference.suffix.lower() not in {".md", ".txt"}:
                continue
            try:
                references.append({"name": reference.name, "content": reference.read_text(encoding="utf-8")})
            except OSError:
                continue
    return {
        "name": entry["name"],
        "metadata": {
            "display_name": entry["display_name"],
            "description": entry["description"],
            "category": entry["category"],
            "stage": entry["stage"],
            "source": entry["source"],
            "writable": entry["writable"],
            "include_tools": entry["include_tools"],
        },
        "content": content,
        "references": references,
    }


def _extract_section(body: str, keyword: str) -> str:
    lines = body.splitlines()
    start: int | None = None
    for index, line in enumerate(lines):
        match = _SECTION_HEADING_PATTERN.match(line)
        if match and keyword in match.group(1):
            start = index
            break
    if start is None:
        return ""
    collected: list[str] = []
    for line in lines[start + 1:]:
        if _SECTION_HEADING_PATTERN.match(line):
            break
        collected.append(line)
    return "\n".join(collected).strip()


def _fit_text(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(_TRUNCATE_SUFFIX):
        return text[:limit]
    return text[: limit - len(_TRUNCATE_SUFFIX)].rstrip() + _TRUNCATE_SUFFIX


def _read_escaped_bugs(entry: dict[str, Any]) -> str:
    path = Path(entry["_path"]).parent / "references" / "escaped-bugs.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not text:
        return ""
    return _fit_text(text, MAX_ESCAPED_BUGS_CHARS)


def _assemble_blocks(blocks: list[str], budget: int) -> str:
    if budget <= 0 or not blocks:
        return ""
    parts: list[str] = []
    used = 0
    remaining = len(blocks)
    for block in blocks:
        remaining -= 1
        if not block:
            continue
        separator = 2 if parts else 0
        available = budget - used - separator
        if available <= 0:
            break
        allowance = available // (remaining + 1)
        piece = _fit_text(block, allowance)
        if not piece:
            continue
        parts.append(piece)
        used += separator + len(piece)
    return "\n\n".join(parts)


def load_skill_guidance(
    skill_names: Iterable[str] | str | None,
    *,
    max_skills: int = MAX_SKILLS,
    max_chars_per_stage: int = MAX_CHARS_PER_STAGE,
) -> SkillGuidance:
    """Load whitelisted generation guidance for the requested skill names.

    Unknown, malformed, duplicate, review/report-only and excess names are
    ignored. Each stage (analysis / case writing) is capped at
    ``max_chars_per_stage`` characters.
    """

    if skill_names is None:
        return SkillGuidance()
    if isinstance(skill_names, str):
        names = [skill_names]
    else:
        names = list(skill_names)

    registry = _load_registry()
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_name in names:
        if not isinstance(raw_name, str):
            continue
        name = raw_name.strip()
        if not name or name in seen or not _SKILL_NAME_PATTERN.match(name):
            continue
        entry = registry.get(name)
        if entry is None:
            continue
        if entry["stage"] in GENERATION_EXCLUDED_STAGES:
            continue
        seen.add(name)
        selected.append(entry)
        if max_skills > 0 and len(selected) >= max_skills:
            break
    if not selected or max_skills <= 0:
        return SkillGuidance()

    guidance = SkillGuidance()
    analysis_blocks: list[str] = []
    case_blocks: list[str] = []
    for entry in selected:
        try:
            text = Path(entry["_path"]).read_text(encoding="utf-8")
        except OSError:
            continue
        parsed = _split_frontmatter(text)
        body = parsed[1] if parsed is not None else text
        analysis = _extract_section(body, "分析阶段规则")
        generation = _extract_section(body, "生成阶段规则")
        anti_patterns = _extract_section(body, "反模式与禁区")
        if not analysis and not generation:
            continue
        if entry["name"] == DEFECT_PATTERNS_SKILL:
            escaped = _read_escaped_bugs(entry)
            if escaped:
                extra = f"### 团队历史坑点（escaped-bugs.md）\n{escaped}"
                analysis = f"{analysis}\n\n{extra}" if analysis else extra
                generation = f"{generation}\n\n{extra}" if generation else extra
        label = f"### 技能：{entry['display_name']}（{entry['name']}）"
        if analysis:
            analysis_blocks.append(f"{label}\n{analysis}")
        case_body = generation
        if anti_patterns:
            case_body = f"{case_body}\n\n### 反模式与禁区\n{anti_patterns}" if case_body else anti_patterns
        if case_body:
            case_blocks.append(f"{label}\n{case_body}")
        guidance.applied_skills.append(entry["name"])
        guidance.display_names[entry["name"]] = entry["display_name"]

    guidance.analysis_rules = _assemble_blocks(analysis_blocks, max_chars_per_stage)
    guidance.case_rules = _assemble_blocks(case_blocks, max_chars_per_stage)
    return guidance