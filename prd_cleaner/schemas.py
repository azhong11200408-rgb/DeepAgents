"""Strict contracts for the PRD cleaning pipeline.

Three layers, matching the three roles:

* ``PageManifest`` — what ``parse_prd`` writes after splitting pages.
* ``PageCard``      — what one ``page_extractor`` subagent returns per page.
* ``CleanPRD``      — what ``prd_auditor`` writes after cross-page review.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Note = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]
PageKind = Literal["cover", "toc", "mindmap", "prototype", "flow", "text", "table", "mixed"]
Tag = Literal["NOT_DEVELOPED", "SUSPECT_BUG", "ENTRY_ONLY"]
MAX_PAGE_TEXT_CHARS = 60_000


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# parse_prd output
# --------------------------------------------------------------------------- #
class PageEntry(StrictModel):
    page_no: Annotated[int, Field(ge=1)]
    image_path: str
    text_path: str
    chars: Annotated[int, Field(ge=0)]
    pictures: Annotated[int, Field(ge=0)] = 0
    has_visual: bool = True
    dropped: bool = False
    drop_reason: str | None = None


class WatermarkHit(StrictModel):
    text: str
    pages: Annotated[int, Field(ge=1)]
    coverage: Annotated[float, Field(ge=0, le=1)]


class ManifestDocument(StrictModel):
    filename: str
    size: Annotated[int, Field(ge=0)]
    cache_key: str


class PageManifest(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    job_id: str
    created_at: str
    document: ManifestDocument
    converter: str = "docling"
    docling: dict[str, Any] = Field(default_factory=dict)
    page_count: Annotated[int, Field(ge=0)]
    kept_count: Annotated[int, Field(ge=0)]
    dropped_count: Annotated[int, Field(ge=0)]
    catalog_path: str | None = None
    watermarks: list[WatermarkHit] = Field(default_factory=list)
    pages: list[PageEntry] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# page_extractor output — one card per page
# --------------------------------------------------------------------------- #
class PageNode(StrictModel):
    """One node of the page-level hierarchy tree (mind map pages included)."""

    title: Short
    level: Annotated[int, Field(ge=1, le=6)] = 1
    note: Note = ""
    children: list[PageNode] = Field(default_factory=list)


class ControlSpec(StrictModel):
    """「控件 → 动作 → 预期结果」，外部箭头批注最终都要落到这个形状上。"""

    control: Short
    action: Text
    expected: Text
    origin: Literal["inline", "annotation"] = "inline"


class AnnotationBinding(StrictModel):
    """外部批注与屏幕内控件的绑定结果，保留批注原文便于人工复核。"""

    annotation: Text
    control: Short
    action: Text
    expected: Text


class Anomaly(StrictModel):
    kind: Literal[
        "not_developed",
        "suspect_bug",
        "missing_button",
        "broken_arrow",
        "ambiguous",
        "typo",
        "other",
    ]
    detail: Text
    where: Note = ""


class PageCard(StrictModel):
    page_no: Annotated[int, Field(ge=1)]
    page_kind: PageKind
    title: Short
    section_path: list[Short] = Field(default_factory=list)
    summary: Text
    hierarchy: list[PageNode] = Field(default_factory=list)
    controls: list[ControlSpec] = Field(default_factory=list)
    annotations: list[AnnotationBinding] = Field(default_factory=list)
    rules: list[Text] = Field(default_factory=list)
    fields: list[Text] = Field(default_factory=list)
    anomalies: list[Anomaly] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


# --------------------------------------------------------------------------- #
# prd_auditor output
# --------------------------------------------------------------------------- #
class GlossaryEntry(StrictModel):
    canonical: Short
    aliases: list[Short] = Field(default_factory=list)
    note: Note = ""


class RequirementItem(StrictModel):
    id: Short
    page_nos: list[Annotated[int, Field(ge=1)]] = Field(min_length=1)
    section: Short
    title: Short
    description: Text
    controls: list[ControlSpec] = Field(default_factory=list)
    rules: list[Text] = Field(default_factory=list)
    tags: list[Tag] = Field(default_factory=list)
    tag_reason: Note = ""


class SectionNode(StrictModel):
    title: Short
    level: Annotated[int, Field(ge=1, le=6)] = 1
    page_nos: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list)
    children: list[SectionNode] = Field(default_factory=list)


class CleanPage(StrictModel):
    page_no: Annotated[int, Field(ge=1)]
    kind: Short
    title: Short
    summary: Text


class CleanPRDSource(StrictModel):
    job_id: str
    filename: str
    page_count: Annotated[int, Field(ge=0)]
    kept_count: Annotated[int, Field(ge=0)]
    audit_model: str = ""


class CleanPRD(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    title: Short
    source: CleanPRDSource
    generated_at: str
    sections: list[SectionNode] = Field(min_length=1)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    items: list[RequirementItem] = Field(min_length=1)
    pages: list[CleanPage] = Field(default_factory=list)


class CardIndexEntry(StrictModel):
    page_no: Annotated[int, Field(ge=1)]
    page_kind: str
    title: str
    section_path: list[str] = Field(default_factory=list)
    summary: str
    control_count: int = 0
    anomaly_count: int = 0


PageNode.model_rebuild()
SectionNode.model_rebuild()