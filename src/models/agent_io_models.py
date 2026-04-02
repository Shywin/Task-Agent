from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator


# ── Input ─────────────────────────────────────────────────────────────────────

class AgentInput(BaseModel):
    instruction: str
    context: dict = Field(default_factory=dict)  # dep task_id → output string

    @field_validator("instruction")
    @classmethod
    def instruction_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("instruction must not be empty")
        return v


# ── Output base ───────────────────────────────────────────────────────────────

class AgentOutput(BaseModel):
    status: Literal["success", "partial", "error"] = "success"
    primary_result: str

    @field_validator("primary_result")
    @classmethod
    def result_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("primary_result must not be empty")
        return v


# ── Per-agent outputs ─────────────────────────────────────────────────────────

class HeraldOutput(AgentOutput):
    messages_read: list[str] = Field(default_factory=list)
    message_sent: str | None = None
    channel: str | None = None


class ScribeOutput(AgentOutput):
    pages_read: list[str] = Field(default_factory=list)
    content_written: bool = False
    page_id: str | None = None


class SurferOutput(AgentOutput):
    query: str = ""
    sources: list[str] = Field(default_factory=list)
    search_summary: str = ""  # the actual synthesized answer from the web search

    @model_validator(mode="after")
    def populate_search_summary(self) -> "SurferOutput":
        if not self.search_summary:
            self.search_summary = self.primary_result
        return self


class MouliOutput(AgentOutput):
    word_count: int = 0


# ── Registry ──────────────────────────────────────────────────────────────────

AGENT_OUTPUT_MODELS: dict[str, type[AgentOutput]] = {
    "herald": HeraldOutput,
    "scribe": ScribeOutput,
    "surfer": SurferOutput,
    "mouli":  MouliOutput,
}
