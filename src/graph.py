"""LangGraph StateGraph for the multi-step translation agent.

Workflow:
    START -> draft_translate -> check_placeholders -> blind_review
          -> [issues & revision_count < max_revisions] -> revise -> check_placeholders
          -> [passed or max_revisions reached] -> human_approval (interrupt)
          -> finalize -> END
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.config import Settings, load_settings
from src.llm import LLMError, TranslationLLM, build_llm_client
from src.schemas import ReviewResult, TranslationState
from src.tools import check_translation, lookup_glossary


def build_graph(
    *,
    llm_client: TranslationLLM | None = None,
    settings: Settings | None = None,
    checkpointer: Any | None = None,
):
    """Compile and return the LangGraph translation workflow."""
    cfg = settings or load_settings()
    client = llm_client or build_llm_client(cfg)
    saver = checkpointer if checkpointer is not None else MemorySaver()

    def draft_translate(state: TranslationState) -> dict[str, Any]:
        source_text = state["source_text"]
        target_lang = state["target_lang"]
        glossary_id = state.get("glossary_id", "default")

        try:
            lookup = lookup_glossary(
                source_text=source_text,
                target_lang=target_lang,
                glossary_id=glossary_id,
            )
            out = client.draft(
                source_text=source_text,
                target_lang=target_lang,
                language_name=lookup["language_name"],
                tone=lookup["tone"],
                glossary_hits=lookup["hits"],
                forbidden_terms=lookup["forbidden_terms"],
            )
        except LLMError as exc:
            return {
                "status": "error",
                "error": str(exc),
                "draft": "",
                "deterministic_errors": [],
                "review": None,
            }
        except (ValueError, KeyError) as exc:
            return {
                "status": "error",
                "error": str(exc),
                "draft": "",
                "deterministic_errors": [],
                "review": None,
            }

        history = list(state.get("revision_history") or [])
        history.append(
            {
                "revision": 0,
                "stage": "draft",
                "text": out.content,
                "neurons": out.neurons,
            }
        )
        return {
            "tone": lookup["tone"],
            "glossary_hits": lookup["hits"],
            "forbidden_terms": lookup["forbidden_terms"],
            "draft": out.content,
            "revision_count": 0,
            "revision_history": history,
            "status": "drafting",
            "usage_neurons": float(state.get("usage_neurons", 0.0)) + out.neurons,
            "error": None,
        }

    def check_placeholders(state: TranslationState) -> dict[str, Any]:
        result = check_translation(
            source_text=state["source_text"],
            translated_text=state.get("draft", ""),
            glossary_hits=state.get("glossary_hits", {}),
            forbidden_terms=state.get("forbidden_terms", []),
            max_length_ratio=state.get("max_length_ratio", 2.0),
        )
        return {
            "deterministic_errors": result.errors,
        }

    def blind_review(state: TranslationState) -> dict[str, Any]:
        target_lang = state["target_lang"]
        glossary_id = state.get("glossary_id", "default")
        lookup = lookup_glossary(
            source_text=state["source_text"],
            target_lang=target_lang,
            glossary_id=glossary_id,
        )
        det_errors = list(state.get("deterministic_errors") or [])

        try:
            review_obj, neurons = client.review(
                source_text=state["source_text"],
                target_lang=target_lang,
                language_name=lookup["language_name"],
                tone=state.get("tone", lookup["tone"]),
                draft=state.get("draft", ""),
                glossary_hits=state.get("glossary_hits", {}),
                forbidden_terms=state.get("forbidden_terms", []),
                deterministic_errors=det_errors,
            )
        except LLMError as exc:
            return {
                "status": "error",
                "error": str(exc),
            }

        # Guardrail: deterministic failures ALWAYS override an overly lenient LLM reviewer.
        merged_issues = list(dict.fromkeys([*det_errors, *review_obj.issues]))
        enforced_passed = bool(review_obj.passed) and len(det_errors) == 0
        final_review = ReviewResult(
            passed=enforced_passed,
            issues=merged_issues,
            suggested_fix=review_obj.suggested_fix,
        )

        # Annotate the latest revision history entry with its review outcome.
        history = list(state.get("revision_history") or [])
        if history:
            latest = dict(history[-1])
            latest["deterministic_errors"] = det_errors
            latest["review_passed"] = final_review.passed
            latest["review_issues"] = final_review.issues
            history[-1] = latest

        return {
            "review": final_review.model_dump(),
            "revision_history": history,
            "usage_neurons": float(state.get("usage_neurons", 0.0)) + neurons,
            "error": None,
        }

    def revise(state: TranslationState) -> dict[str, Any]:
        target_lang = state["target_lang"]
        glossary_id = state.get("glossary_id", "default")
        lookup = lookup_glossary(
            source_text=state["source_text"],
            target_lang=target_lang,
            glossary_id=glossary_id,
        )
        review_data = state.get("review") or {}
        issues = list(review_data.get("issues") or [])
        next_revision = int(state.get("revision_count", 0)) + 1

        try:
            out = client.revise(
                source_text=state["source_text"],
                target_lang=target_lang,
                language_name=lookup["language_name"],
                tone=state.get("tone", lookup["tone"]),
                glossary_hits=state.get("glossary_hits", {}),
                forbidden_terms=state.get("forbidden_terms", []),
                previous_draft=state.get("draft", ""),
                issues=issues,
            )
        except LLMError as exc:
            return {
                "status": "error",
                "error": str(exc),
            }

        history = list(state.get("revision_history") or [])
        history.append(
            {
                "revision": next_revision,
                "stage": "revise",
                "text": out.content,
                "neurons": out.neurons,
            }
        )
        return {
            "draft": out.content,
            "revision_count": next_revision,
            "revision_history": history,
            "status": "drafting",
            "usage_neurons": float(state.get("usage_neurons", 0.0)) + out.neurons,
            "error": None,
        }

    def human_approval(state: TranslationState) -> dict[str, Any]:
        # Keep everything before interrupt() pure and side-effect-free because LangGraph
        # re-executes this node from the top when resumed via Command(resume=...).
        decision = interrupt(
            {
                "source_text": state["source_text"],
                "target_lang": state["target_lang"],
                "draft": state.get("draft", ""),
                "deterministic_errors": state.get("deterministic_errors", []),
                "review": state.get("review"),
                "revision_count": state.get("revision_count", 0),
                "message": "Approve, edit, or reject this translation before finalizing.",
            }
        )
        if not isinstance(decision, dict):
            decision = {"approved": bool(decision)}

        approved = bool(decision.get("approved", False))
        edited_text = decision.get("edited_text")
        reviewer_note = decision.get("reviewer_note")

        if approved:
            final_text = (
                edited_text.strip()
                if isinstance(edited_text, str) and edited_text.strip()
                else state.get("draft", "")
            )
            status = "approved"
        else:
            final_text = None
            status = "rejected"

        history = list(state.get("revision_history") or [])
        history.append(
            {
                "revision": state.get("revision_count", 0),
                "stage": "human_approval",
                "approved": approved,
                "edited": bool(isinstance(edited_text, str) and edited_text.strip()),
                "reviewer_note": reviewer_note,
            }
        )
        return {
            "status": status,
            "final_text": final_text,
            "revision_history": history,
        }

    def finalize(state: TranslationState) -> dict[str, Any]:
        return {"status": state.get("status", "approved")}

    def route_after_draft(state: TranslationState) -> str:
        return "end" if state.get("error") else "check_placeholders"

    def route_after_review(state: TranslationState) -> str:
        if state.get("error"):
            return "end"
        review = state.get("review") or {}
        passed = bool(review.get("passed", False))
        revision_count = int(state.get("revision_count", 0))
        if not passed and revision_count < cfg.max_revisions:
            return "revise"
        return "human_approval"

    def route_after_revise(state: TranslationState) -> str:
        return "end" if state.get("error") else "check_placeholders"

    workflow = StateGraph(TranslationState)
    workflow.add_node("draft_translate", draft_translate)
    workflow.add_node("check_placeholders", check_placeholders)
    workflow.add_node("blind_review", blind_review)
    workflow.add_node("revise", revise)
    workflow.add_node("human_approval", human_approval)
    workflow.add_node("finalize", finalize)

    workflow.add_edge(START, "draft_translate")
    workflow.add_conditional_edges(
        "draft_translate",
        route_after_draft,
        {"check_placeholders": "check_placeholders", "end": END},
    )
    workflow.add_edge("check_placeholders", "blind_review")
    workflow.add_conditional_edges(
        "blind_review",
        route_after_review,
        {"revise": "revise", "human_approval": "human_approval", "end": END},
    )
    workflow.add_conditional_edges(
        "revise",
        route_after_revise,
        {"check_placeholders": "check_placeholders", "end": END},
    )
    workflow.add_edge("human_approval", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile(checkpointer=saver)


def make_initial_state(
    *,
    source_text: str,
    target_lang: str,
    glossary_id: str = "default",
    max_length_ratio: float = 2.0,
) -> TranslationState:
    """Create the initial TranslationState dict for a new graph run."""
    return {
        "source_text": source_text,
        "target_lang": target_lang,
        "glossary_id": glossary_id,
        "tone": "",
        "glossary_hits": {},
        "forbidden_terms": [],
        "max_length_ratio": max_length_ratio,
        "draft": "",
        "deterministic_errors": [],
        "review": None,
        "revision_count": 0,
        "revision_history": [],
        "status": "drafting",
        "final_text": None,
        "usage_neurons": 0.0,
        "error": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the LangGraph translation workflow.")
    parser.add_argument("--mock", action="store_true", help="Force offline mock LLM (0 API calls).")
    parser.add_argument(
        "--text",
        default="Welcome to Northstar Cloud, {name}. Your workspace is ready.",
        help="Source English string to translate.",
    )
    parser.add_argument("--lang", default="de", help="Target language code (de, fr, hi).")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Automatically resume the human approval interrupt as approved.",
    )
    args = parser.parse_args()

    if args.mock:
        # Ensure --mock makes zero outbound calls (including LangSmith tracing).
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    settings = load_settings(force_mock=True if args.mock else None)
    graph = build_graph(settings=settings)
    thread_id = f"smoke-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = make_initial_state(source_text=args.text, target_lang=args.lang)
    result = graph.invoke(initial_state, config=config)

    if "__interrupt__" in result:
        status = "awaiting_approval"
        if args.approve:
            result = graph.invoke(Command(resume={"approved": True}), config=config)
            status = result.get("status", "approved")
    else:
        status = result.get("status", "done")

    summary = {
        "mode": settings.mode,
        "model": settings.active_model,
        "thread_id": thread_id,
        "status": status,
        "draft": result.get("draft"),
        "final_text": result.get("final_text"),
        "deterministic_errors": result.get("deterministic_errors"),
        "review": result.get("review"),
        "revision_count": result.get("revision_count"),
        "usage_neurons": result.get("usage_neurons"),
        "error": result.get("error"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
