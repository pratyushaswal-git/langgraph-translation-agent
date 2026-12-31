"""Offline tests for the baseline vs. LangGraph evaluation harness."""

from __future__ import annotations

from src.config import Settings
from src.eval import load_eval_dataset, run_eval, summarize_mode_results


def _mock_settings() -> Settings:
    return Settings(
        use_mock_llm=True,
        cf_account_id="",
        cf_api_token="",
        cf_model="mock-deterministic-v1",
        langsmith_tracing=False,
        langsmith_project="test",
        langsmith_endpoint="https://aws.api.smith.langchain.com",
        max_revisions=2,
    )


def test_load_eval_dataset_limit() -> None:
    full = load_eval_dataset()
    limited = load_eval_dataset(limit=3)
    assert len(full["cases"]) == 14
    assert len(limited["cases"]) == 3


def test_run_eval_mock_baseline_vs_graph() -> None:
    report = run_eval(modes=["baseline", "graph"], settings=_mock_settings(), limit=4)
    assert report["execution_mode"] == "mock"
    assert report["case_count"] == 4
    assert set(report["modes"].keys()) == {"baseline", "graph"}

    base_summary = report["modes"]["baseline"]["summary"]
    graph_summary = report["modes"]["graph"]["summary"]

    # Mock baseline intentionally omits glossary lookup, so it misses translated glossary terms.
    assert graph_summary["pass_rate"] > base_summary["pass_rate"]
    assert graph_summary["passed_cases"] == 4
    assert graph_summary["usage_neurons"]["total"] == 0.0
    assert base_summary["runtime_errors"] == 0
    assert graph_summary["runtime_errors"] == 0


def test_summarize_mode_results_empty() -> None:
    assert summarize_mode_results([]) == {"total_cases": 0}
