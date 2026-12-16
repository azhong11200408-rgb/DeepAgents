"""Serializable LangGraph state; large content stays outside checkpoints."""

from typing import NotRequired, TypedDict

from deepagents.graph import DeepAgentState


class ActiveDocument(TypedDict):
    document_id: str
    filename: str
    size: int


class CaseAgentState(DeepAgentState):
    active_document: NotRequired[ActiveDocument | None]
