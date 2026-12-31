"""Pydantic schemas and LangGraph state definition."""

from typing import TypedDict

from pydantic import BaseModel, Field


class ReviewResult(BaseModel):
    """Structured output returned by the blind reviewer node."""

    passed: bool
    issues: list[str] = Field(default_factory=list)
    suggested_fix: str | None = None


class DeterministicCheckResult(BaseModel):
    """Outcome of rule-based placeholder, glossary, and length checks."""

    passed: bool
    errors: list[str] = Field(default_factory=list)
    missing_placeholders: list[str] = Field(default_factory=list)
    extra_placeholders: list[str] = Field(default_factory=list)
    missing_required_terms: list[str] = Field(default_factory=list)
    forbidden_term_hits: list[str] = Field(default_factory=list)
    length_ratio: float = 0.0
    exceeded_max_length: bool = False


class TranslationState(TypedDict, total=False):
    """Shared state passed between nodes in the LangGraph workflow."""

    source_text: str
    target_lang: str
    glossary_id: str
    tone: str
    glossary_hits: dict[str, str]
    forbidden_terms: list[str]
    max_length_ratio: float
    draft: str
    deterministic_errors: list[str]
    review: dict | None
    revision_count: int
    revision_history: list[dict]
    status: str  # drafting | awaiting_approval | approved | rejected | error
    final_text: str | None
    usage_neurons: float
    error: str | None


class TranslateRequest(BaseModel):
    """Request body for POST /translate."""

    text: str = Field(..., min_length=1, max_length=2000)
    target_lang: str = Field(..., min_length=2, max_length=10)
    glossary_id: str = Field(default="default", min_length=1, max_length=64)
    max_length_ratio: float = Field(default=2.0, gt=0.5, le=5.0)


class ResumeRequest(BaseModel):
    """Request body for POST /translate/{thread_id}/resume."""

    approved: bool
    edited_text: str | None = Field(default=None, max_length=4000)
    reviewer_note: str | None = Field(default=None, max_length=500)


class TranslateResponse(BaseModel):
    """Response body for translation start/resume endpoints."""

    thread_id: str
    status: str
    target_lang: str
    draft: str
    final_text: str | None = None
    review: ReviewResult | None = None
    checks: DeterministicCheckResult | dict = Field(default_factory=dict)
    revision_count: int = 0
    usage_neurons: float = 0.0
    error: str | None = None


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    mode: str
    model: str


class ThreadStateResponse(BaseModel):
    """Response body for GET /translate/{thread_id}."""

    thread_id: str
    status: str
    source_text: str
    target_lang: str
    glossary_id: str
    glossary_hits: dict[str, str] = Field(default_factory=dict)
    draft: str = ""
    final_text: str | None = None
    review: ReviewResult | None = None
    checks: DeterministicCheckResult | dict = Field(default_factory=dict)
    revision_count: int = 0
    revision_history: list[dict] = Field(default_factory=list)
    awaiting_approval: bool = False
    usage_neurons: float = 0.0
    error: str | None = None
