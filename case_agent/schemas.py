"""Strict contracts shared by the generator, storage, API and frontend."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Locale = Literal["zh", "en"]
CaseCategory = Literal[
    "positive",
    "negative",
    "boundary",
    "permission",
    "exception",
    "state_transition",
]

MAX_FILE_BYTES = 20 * 1024 * 1024
# 解析后的 Markdown 上限：生成阶段已按 6000 字符分块并并发处理，
# 因此大文档不再直接拒绝，只拦截会明显拖垮成本与耗时的超大规模文档。
MAX_DOCUMENT_CHARS = 400_000
# 单次生成的测试点上限：分批（每批 3 个测试点）并发生成用例，上限随之放宽。
MAX_TEST_POINTS = 400
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md"} | IMAGE_EXTENSIONS


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentMetadata(StrictModel):
    document_id: str
    filename: str
    size: Annotated[int, Field(gt=0, le=MAX_FILE_BYTES)]
    created_at: str


class ParsedDocument(StrictModel):
    filename: str
    markdown: str


class PointDetails(StrictModel):
    title: Text
    business_rule: Text
    scenario: Text


class PointDraft(PointDetails):
    source_ids: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        min_length=1,
        max_length=4,
    )


class Analysis(StrictModel):
    points: list[PointDraft] = Field(default_factory=list, max_length=30)
    open_questions: list[Text] = Field(default_factory=list, max_length=20)


class TestPoint(PointDetails):
    id: str
    source_excerpt: Text
    source_chunk: Annotated[int, Field(ge=1)]


class Step(StrictModel):
    action: Text
    expected_result: Text


class CaseDraft(StrictModel):
    point_id: Text
    title: Text
    priority: Literal["P0", "P1", "P2", "P3"]
    category: CaseCategory
    preconditions: list[Text] = Field(min_length=1, max_length=15)
    test_data: list[Text] = Field(default_factory=list, max_length=15)
    steps: list[Step] = Field(min_length=1, max_length=20)
    assumptions: list[Text] = Field(default_factory=list, max_length=15)


class CaseBatch(StrictModel):
    cases: list[CaseDraft] = Field(min_length=1, max_length=30)


class TestCase(CaseDraft):
    id: str


class TestSuite(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    suite_id: str
    title: str
    document: DocumentMetadata
    model_id: str
    locale: Locale
    focus: str = ""
    generated_at: str
    points: list[TestPoint]
    cases: list[TestCase]
    open_questions: list[str]
    applied_skills: list[str] = Field(default_factory=list)


class TestSuiteUpdate(StrictModel):
    """Editable fields accepted by PUT /test-suites/{suite_id}."""

    title: Text | None = None
    points: list[TestPoint]
    cases: list[TestCase]
    open_questions: list[str] = Field(default_factory=list)
