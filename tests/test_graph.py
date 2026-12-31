"""Offline tests for the LangGraph translation StateGraph and LLM helpers."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.config import Settings
from src.graph import build_graph, make_initial_state
from src.llm import LLMCallOutput, LLMQuotaError, MockLLMClient, parse_review_json
from src.schemas import ReviewResult


def _mock_settings(max_revisions: int = 2) -> Settings:
    return Settings(
        use_mock_llm=True,
        cf_account_id="",
        cf_api_token="",
        cf_model="mock-deterministic-v1",
        langsmith_tracing=False,
        langsmith_project="test",
        langsmith_endpoint="https://api.smith.langchain.com",
        max_revisions=max_revisions,
    )


class _ScriptedLLM:
    """Fake LLM that returns scripted drafts and reviews to test branching logic."""

    mode = "mock"
    model_name = "scripted-test"

    def __init__(
        self,
        *,
        draft_text: str,
        revise_texts: list[str] | None = None,
        review_results: list[ReviewResult] | None = None,
        raise_on_draft: Exception | None = None,
    ) -> None:
        self.draft_text = draft_text
        self.revise_texts = list(revise_texts or [])
        self.review_results = list(review_results or [])
        self.raise_on_draft = raise_on_draft
        self.draft_calls = 0
        self.revise_calls = 0
        self.review_calls = 0
        self.last_review_args: dict = {}

    def draft(self, **kwargs) -> LLMCallOutput:
        self.draft_calls += 1
        if self.raise_on_draft is not None:
            raise self.raise_on_draft
        return LLMCallOutput(content=self.draft_text, neurons=1.5)

    def revise(self, **kwargs) -> LLMCallOutput:
        self.revise_calls += 1
        text = self.revise_texts.pop(0) if self.revise_texts else self.draft_text
        return LLMCallOutput(content=text, neurons=1.0)

    def review(self, **kwargs) -> tuple[ReviewResult, float]:
        self.review_calls += 1
        self.last_review_args = kwargs
        if self.review_results:
            return self.review_results.pop(0), 0.5
        return ReviewResult(passed=True, issues=[]), 0.5


def test_happy_path_interrupt_and_approve() -> None:
    graph = build_graph(llm_client=MockLLMClient(), settings=_mock_settings(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-approve"}}
    state = make_initial_state(
        source_text="Welcome to Northstar Cloud, {name}. Your workspace is ready.",
        target_lang="de",
    )

    paused = graph.invoke(state, config=config)
    assert "__interrupt__" in paused
    assert paused["deterministic_errors"] == []
    assert paused["review"]["passed"] is True
    assert paused["revision_count"] == 0
    assert "{name}" in paused["draft"]
    assert "Northstar Cloud" in paused["draft"]
    assert "Arbeitsbereich" in paused["draft"]

    resumed = graph.invoke(Command(resume={"approved": True}), config=config)
    assert resumed["status"] == "approved"
    assert resumed["final_text"] == paused["draft"]


def test_human_approval_edit_and_reject() -> None:
    graph = build_graph(llm_client=MockLLMClient(), settings=_mock_settings(), checkpointer=MemorySaver())

    edit_cfg = {"configurable": {"thread_id": "t-edit"}}
    graph.invoke(make_initial_state(source_text="Deploy now", target_lang="fr"), config=edit_cfg)
    edited = graph.invoke(
        Command(resume={"approved": True, "edited_text": "Déployer maintenant", "reviewer_note": "tightened"}),
        config=edit_cfg,
    )
    assert edited["status"] == "approved"
    assert edited["final_text"] == "Déployer maintenant"

    reject_cfg = {"configurable": {"thread_id": "t-reject"}}
    graph.invoke(make_initial_state(source_text="Deploy now", target_lang="fr"), config=reject_cfg)
    rejected = graph.invoke(
        Command(resume={"approved": False, "reviewer_note": "wrong tone"}),
        config=reject_cfg,
    )
    assert rejected["status"] == "rejected"
    assert rejected["final_text"] is None


def test_revise_loop_fixes_missing_placeholder() -> None:
    llm = _ScriptedLLM(
        draft_text="Willkommen bei Northstar Cloud. Ihr Arbeitsbereich ist bereit.",  # missing {name}
        revise_texts=["Willkommen bei Northstar Cloud, {name}. Ihr Arbeitsbereich ist bereit."],
        review_results=[
            ReviewResult(passed=True, issues=[]),  # deliberately lenient; guardrail must override!
            ReviewResult(passed=True, issues=[]),
        ],
    )
    graph = build_graph(llm_client=llm, settings=_mock_settings(max_revisions=2), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-revise-once"}}
    state = make_initial_state(
        source_text="Welcome to Northstar Cloud, {name}. Your workspace is ready.",
        target_lang="de",
    )

    paused = graph.invoke(state, config=config)
    assert "__interrupt__" in paused
    assert llm.draft_calls == 1
    assert llm.revise_calls == 1
    assert llm.review_calls == 2
    assert paused["revision_count"] == 1
    assert paused["deterministic_errors"] == []
    assert paused["review"]["passed"] is True
    assert paused["usage_neurons"] == 3.5  # 1.5 draft + 0.5 review + 1.0 revise + 0.5 review
    assert len(paused["revision_history"]) == 2
    assert paused["revision_history"][0]["review_passed"] is False
    assert paused["revision_history"][1]["review_passed"] is True


def test_max_revisions_cap_stops_looping() -> None:
    llm = _ScriptedLLM(
        draft_text="Nordstern-Cloud ohne Platzhalter",
        revise_texts=["Nordstern-Cloud immer noch falsch", "Nordstern-Cloud wieder falsch"],
        review_results=[
            ReviewResult(passed=True, issues=[]),
            ReviewResult(passed=True, issues=[]),
            ReviewResult(passed=True, issues=[]),
        ],
    )
    graph = build_graph(llm_client=llm, settings=_mock_settings(max_revisions=2), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-cap"}}
    state = make_initial_state(
        source_text="Welcome to Northstar Cloud, {name}.",
        target_lang="de",
    )

    paused = graph.invoke(state, config=config)
    assert "__interrupt__" in paused
    assert llm.revise_calls == 2
    assert paused["revision_count"] == 2
    assert paused["review"]["passed"] is False
    assert any("Missing placeholder" in err for err in paused["deterministic_errors"])
    assert any("Forbidden translation" in err for err in paused["deterministic_errors"])


def test_quota_error_short_circuits_cleanly() -> None:
    llm = _ScriptedLLM(
        draft_text="",
        raise_on_draft=LLMQuotaError("Daily neuron quota exhausted."),
    )
    graph = build_graph(llm_client=llm, settings=_mock_settings(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t-quota"}}

    result = graph.invoke(
        make_initial_state(source_text="Hello {name}", target_lang="de"),
        config=config,
    )
    assert "__interrupt__" not in result
    assert result["status"] == "error"
    assert "quota" in result["error"].lower()
    assert llm.review_calls == 0
    assert llm.revise_calls == 0


def test_parse_review_json_handles_fences_and_garbage() -> None:
    fenced = '```json\n{"passed": false, "issues": ["Too informal"], "suggested_fix": "Sie..."}\n```'
    parsed = parse_review_json(fenced)
    assert parsed.passed is False
    assert parsed.issues == ["Too informal"]
    assert parsed.suggested_fix == "Sie..."

    invalid = parse_review_json("Sorry, I cannot comply.")
    assert invalid.passed is False
    assert "non-JSON" in invalid.issues[0]
