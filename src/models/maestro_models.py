from typing import Literal
from pydantic import BaseModel, Field


class SubTask(BaseModel):
    task_id: str
    description: str
    agent: Literal["scribe", "herald", "surfer", "mouli"]
    depends_on: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    reasoning: str
    subtasks: list[SubTask]
    synthesis_instructions: str
    dependency_graph: dict[str, list[str]] = Field(default_factory=dict)
    requires_approval: list[str] = Field(default_factory=list)


class ArchitectPlan(BaseModel):
    reasoning: str
    subtasks: list[SubTask]
    synthesis_instructions: str
    dependency_graph: dict[str, list[str]] = Field(default_factory=dict)
    requires_approval: list[str] = Field(default_factory=list)
    estimated_risk: Literal["low", "medium", "high"] = "low"


class JudgeVerdict(BaseModel):
    task_id: str
    passed: bool
    feedback: str
    score: int  # 1–5
    hallucination_flags: list[str] = Field(default_factory=list)
    missing_tool_calls: bool = False
    suggested_retry_instruction: str = ""


class MemoryEntry(BaseModel):
    entry_id: str
    session_id: str
    task_id: str
    content: str
    metadata: dict = Field(default_factory=dict)
    timestamp: str  # ISO 8601


class ArchivistContext(BaseModel):
    relevant_memories: list[MemoryEntry]
    summary: str  # one paragraph summary for Maestro


class ApprovalRequest(BaseModel):
    task_id: str
    agent: str
    description: str
    reason_for_approval: str
    approved: bool = False
    rejection_reason: str = ""


class ToolEntry(BaseModel):
    name: str
    description: str = ""
    agent_owner: str
    requires_approval: bool = False
    mcp_server: str | None = None
    is_destructive: bool = False


# Kept for backwards compatibility
class ValidationResult(BaseModel):
    task_id: str
    passed: bool
    feedback: str
    score: int  # 1–5, informational
