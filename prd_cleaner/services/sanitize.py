"""Page-level cleaning helpers: text rebuilding, watermark removal, blank pages.

These are the "coarse" steps that must stay in code, not in a model: they are
deterministic, cheap, and explainable to a human reviewer through the manifest.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from prd_cleaner.schemas import WatermarkHit


HEADING_LABELS = {"section_header", "title", "document_index", "page_header", "page_footer"}
PICTURE_KINDS = {"picture"}
_LEADER_PATTERN = re.compile(r"[.．·…]{2,}")
_NON_TEXT_PATTERN = re.compile(r"[\s\u200b\u200c\u200d\ufeff]+")


@dataclass(frozen=True)
class Block:
    """One layout block of a page, in reading order."""

    kind: str
    text: str
    page_no: int
    label: str = ""


@dataclass
class PageBundle:
    """Everything the pipeline keeps per page."""

    page_no: int
    blocks: list[Block] = field(default_factory=list)
    pictures: int = 0

    def text(self) -> str:
        parts = [block.text for block in self.blocks if block.text.strip()]
        return "\n\n".join(parts).strip()


# --------------------------------------------------------------------------- #
# docling JSON → ordered blocks
# --------------------------------------------------------------------------- #
def _resolve(jc: dict[str, Any], ref: Any) -> Any:
    if not isinstance(ref, dict):
        return None
    target = ref.get("$ref")
    if not isinstance(target, str) or not target.startswith("#/"):
        return None
    node: Any = jc
    for part in target[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list):
            try:
                node = node[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return node


def _table_text(node: dict[str, Any]) -> str:
    data = node.get("data") or {}
    cells = data.get("table_cells") or []
    rows: dict[int, dict[int, str]] = {}
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        text = (cell.get("text") or "").strip()
        if not text:
            continue
        row = cell.get("start_row_offset_idx")
        column = cell.get("start_col_offset_idx")
        if not isinstance(row, int) or not isinstance(column, int):
            continue
        rows.setdefault(row, {})[column] = text
    lines = []
    for row in sorted(rows):
        columns = rows[row]
        lines.append(" | ".join(columns[col] for col in sorted(columns)))
    return "\n".join(lines)


def _graph_text(node: dict[str, Any]) -> str:
    graph = node.get("graph") or {}
    cells = graph.get("cells") if isinstance(graph, dict) else None
    if not isinstance(cells, list):
        return ""
    values = [str(cell.get("text") or "").strip() for cell in cells if isinstance(cell, dict)]
    values = [value for value in values if value]
    return "：".join(values[:2]) if len(values) >= 2 else "".join(values)


def _block_text(node: dict[str, Any], kind: str) -> str:
    try:
        if kind == "table":
            return _table_text(node)
        if kind in {"key_value", "form"}:
            return _graph_text(node)
        if kind == "text":
            return str(node.get("text") or "").strip()
    except (AttributeError, TypeError, ValueError):
        return ""
    return ""


def _kind_of(self_ref: str) -> str:
    if self_ref.startswith("#/texts/"):
        return "text"
    if self_ref.startswith("#/tables/"):
        return "table"
    if self_ref.startswith("#/pictures/"):
        return "picture"
    if self_ref.startswith("#/key_value_items/"):
        return "key_value"
    if self_ref.startswith("#/form_items/"):
        return "form"
    return "other"


def _page_no_of(node: dict[str, Any]) -> int | None:
    prov = node.get("prov")
    if isinstance(prov, list) and prov and isinstance(prov[0], dict):
        candidate = prov[0].get("page_no")
        if isinstance(candidate, int):
            return candidate
    return None


def _collect_nodes(jc: dict[str, Any]) -> list[dict[str, Any]]:
    """Walk ``body.children`` in reading order; fall back to array order."""
    body = jc.get("body")
    ordered: list[dict[str, Any]] = []
    if isinstance(body, dict) and isinstance(body.get("children"), list):

        def walk(ref: Any) -> None:
            node = _resolve(jc, ref)
            if not isinstance(node, dict):
                return
            self_ref = node.get("self_ref") or ""
            if isinstance(self_ref, str) and self_ref.startswith("#/groups/"):
                for child in node.get("children") or []:
                    walk(child)
                return
            ordered.append(node)

        for child in body["children"]:
            walk(child)
        if ordered:
            return ordered

    for key in ("texts", "tables", "pictures", "key_value_items", "form_items"):
        for node in jc.get(key) or []:
            if isinstance(node, dict):
                ordered.append(node)
    return ordered


def collect_pages(json_content: dict[str, Any], page_count: int) -> dict[int, PageBundle]:
    """Group ordered blocks into per-page bundles."""
    pages: dict[int, PageBundle] = {
        page_no: PageBundle(page_no=page_no) for page_no in range(1, page_count + 1)
    }
    for node in _collect_nodes(json_content):
        page_no = _page_no_of(node)
        if page_no is None or page_no < 1:
            continue
        bundle = pages.setdefault(page_no, PageBundle(page_no=page_no))
        self_ref = node.get("self_ref") or ""
        kind = _kind_of(self_ref) if isinstance(self_ref, str) else "other"
        if kind == "picture":
            bundle.pictures += 1
            continue
        text = _block_text(node, kind)
        if text:
            bundle.blocks.append(
                Block(
                    kind=kind,
                    text=text,
                    page_no=page_no,
                    label=str(node.get("label") or ""),
                )
            )
    return pages


# --------------------------------------------------------------------------- #
# watermark removal
# --------------------------------------------------------------------------- #
def normalize_line(text: str) -> str:
    return _NON_TEXT_PATTERN.sub("", text).lower()


def _watermark_patterns_from_env() -> list[str]:
    raw = os.getenv("PRD_WATERMARK_PATTERNS", "")
    return [item.strip() for item in raw.split("|") if item.strip()]


def _iter_lines(bundle: PageBundle) -> Iterable[tuple[Block, str]]:
    for block in bundle.blocks:
        if block.label in HEADING_LABELS:
            continue
        for line in block.text.splitlines():
            yield block, line


def detect_watermarks(
    pages: dict[int, PageBundle],
    *,
    min_pages: int = 3,
    min_coverage: float = 0.6,
) -> list[WatermarkHit]:
    """Find short non-heading lines that repeat across most pages."""
    total = max(len(pages), 1)
    counts: dict[str, set[int]] = {}
    for page_no, bundle in pages.items():
        seen: set[str] = set()
        for _, line in _iter_lines(bundle):
            norm = normalize_line(line)
            if not 4 <= len(norm) <= 40 or norm in seen:
                continue
            seen.add(norm)
            counts.setdefault(norm, set()).add(page_no)
    hits: list[WatermarkHit] = []
    for norm, page_nos in counts.items():
        if len(page_nos) < min_pages:
            continue
        coverage = len(page_nos) / total
        if coverage < min_coverage:
            continue
        hits.append(
            WatermarkHit(text=norm, pages=len(page_nos), coverage=round(coverage, 3))
        )
    hits.sort(key=lambda hit: (-hit.pages, -len(hit.text)))
    return hits


def _phrase_regex(phrase: str) -> re.Pattern[str]:
    body = r"\s*".join(re.escape(char) for char in phrase)
    return re.compile(body, re.IGNORECASE)


def strip_watermarks(
    pages: dict[int, PageBundle],
    hits: list[WatermarkHit],
) -> dict[int, int]:
    """Remove detected watermark text from every page; returns removed line counts."""
    patterns = [_phrase_regex(hit.text) for hit in hits]
    patterns.extend(_phrase_regex(normalize_line(item)) for item in _watermark_patterns_from_env())
    removed: dict[int, int] = {}
    if not patterns:
        return removed
    for page_no, bundle in pages.items():
        count = 0
        new_blocks: list[Block] = []
        for block in bundle.blocks:
            lines: list[str] = []
            for line in block.text.splitlines():
                norm = normalize_line(line)
                cleaned = line
                for pattern in patterns:
                    if not norm:
                        break
                    cleaned = pattern.sub("", cleaned)
                if norm and cleaned == line:
                    lines.append(line)
                    continue
                if cleaned.strip():
                    lines.append(re.sub(r"[ \t]{2,}", " ", cleaned).strip())
                else:
                    count += 1
            text = "\n".join(lines).strip()
            if text:
                new_blocks.append(
                    Block(kind=block.kind, text=text, page_no=block.page_no, label=block.label)
                )
        bundle.blocks = new_blocks
        if count:
            removed[page_no] = count
    return removed


# --------------------------------------------------------------------------- #
# blank page detection
# --------------------------------------------------------------------------- #
def significant_chars(text: str) -> int:
    return sum(1 for char in text if char.isalnum())


def body_chars(bundle: PageBundle) -> int:
    """Chars that carry requirement content: body text only, no headings, no tables."""
    return sum(
        significant_chars(block.text)
        for block in bundle.blocks
        if block.kind != "table" and block.label not in HEADING_LABELS
    )


def table_chars(bundle: PageBundle) -> int:
    return sum(
        significant_chars(block.text) for block in bundle.blocks if block.kind == "table"
    )


def page_drop_reason(
    bundle: PageBundle,
    *,
    min_body_chars: int = 4,
    min_table_chars: int = 12,
) -> str | None:
    """Return why a page is worthless for extraction, or ``None`` to keep it."""
    if bundle.pictures > 0:
        # A page that is only a diagram / prototype shot still carries requirements.
        return None
    if not bundle.blocks:
        return "no_text"
    if body_chars(bundle) < min_body_chars and table_chars(bundle) < min_table_chars:
        # 封面 / 修订记录这种只有标题和空白表格格子的页面
        return "cover_or_template"
    return None


def find_catalog_pages(pages: dict[int, PageBundle], *, max_page: int = 8) -> list[int]:
    found: list[int] = []
    for page_no in sorted(pages):
        if page_no > max_page:
            break
        text = pages[page_no].text()
        head = text[:400]
        if "目录" not in head:
            continue
        leaders = sum(len(match) for match in _LEADER_PATTERN.findall(text))
        lines = [line for line in text.splitlines() if line.strip()]
        numbered = sum(1 for line in lines if re.search(r"\d\s*$", line))
        if leaders >= 3 or numbered >= 5:
            found.append(page_no)
    return found