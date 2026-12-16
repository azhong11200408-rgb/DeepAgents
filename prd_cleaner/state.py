"""Serializable LangGraph state for the PRD cleaning graph."""

from typing import NotRequired, TypedDict

from deepagents.graph import DeepAgentState


class ActiveDocument(TypedDict):
    document_id: str
    filename: str
    size: int


class PrdJob(TypedDict):
    job_id: str
    manifest_path: str
    clean_prd_path: str
    issues_path: str


class PrdCleanState(DeepAgentState):
    active_document: NotRequired[ActiveDocument | None]
    prd_job: NotRequired[PrdJob | None]