"""Evaluation harness comparing a single-prompt baseline vs. the LangGraph workflow.

CLI examples:
    python -m src.eval --mock
    python -m src.eval --mode graph --limit 3
    python -m src.eval --mode baseline,graph --upload-langsmith
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from src.config import Settings, load_settings
from src.graph import build_graph, make_initial_state
from src.llm import (
    LLMError,
    LLMQuotaError,
    LLMServiceError,
    MockLLMClient,
    TranslationLLM,
    build_llm_client,
    extract_usage_neurons,
)
from src.tools import check_translation

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_PATH = REPO_ROOT / "data" / "eval_set.yaml"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

LANG_NAMES = {
    "de": "German",
    "fr": "French",
    "hi": "Hindi",
}


def load_eval_dataset(path: Path = DEFAULT_EVAL_PATH, limit: int | None = None) -> dict[str, Any]:
    """Load synthetic evaluation cases from YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = list(data.get("cases", []))
    if limit is not None and limit > 0:
        cases = cases[:limit]
    return {
        "dataset_name": data.get("dataset_name", "translation-eval"),
        "description": data.get("description", ""),
        "cases": cases,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def summarize_mode_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate objective metrics for one evaluation mode (baseline or graph)."""
    total = len(records)
    if total == 0:
        return {"total_cases": 0}

    passed_count = sum(1 for r in records if r["passed"])
    ph_ok = sum(1 for r in records if not r["missing_placeholders"] and not r["extra_placeholders"])
    req_ok = sum(1 for r in records if not r["missing_required_terms"])
    forb_ok = sum(1 for r in records if not r["forbidden_term_hits"])
    len_ok = sum(1 for r in records if not r["exceeded_max_length"] and r["output"].strip())
    error_count = sum(1 for r in records if r.get("error"))

    latencies = [float(r["latency_ms"]) for r in records]
    revisions = [int(r.get("revision_count", 0)) for r in records]
    neurons = [float(r.get("usage_neurons", 0.0)) for r in records]

    return {
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate": round(passed_count / total, 4),
        "placeholder_pass_rate": round(ph_ok / total, 4),
        "required_terms_pass_rate": round(req_ok / total, 4),
        "forbidden_terms_clean_rate": round(forb_ok / total, 4),
        "length_ok_rate": round(len_ok / total, 4),
        "runtime_errors": error_count,
        "latency_ms": {
            "median": round(statistics.median(latencies), 2),
            "p95": _percentile(latencies, 95),
            "mean": round(statistics.mean(latencies), 2),
            "total": round(sum(latencies), 2),
        },
        "revisions": {
            "total": sum(revisions),
            "avg": round(statistics.mean(revisions), 2),
            "cases_revised": sum(1 for rev in revisions if rev > 0),
        },
        "usage_neurons": {
            "total": round(sum(neurons), 4),
            "avg_per_case": round(statistics.mean(neurons), 4),
        },
    }


def _run_baseline_call(
    case: dict[str, Any],
    *,
    settings: Settings,
    mock_client: MockLLMClient | None = None,
    chat_llm: ChatOpenAI | None = None,
) -> tuple[str, float]:
    """Single-prompt naive translation baseline (no glossary lookup, no review, no revise)."""
    source_text = case["source_text"]
    target_lang = case["target_lang"]
    lang_name = LANG_NAMES.get(target_lang.lower(), target_lang)

    if settings.use_mock_llm:
        client = mock_client or MockLLMClient()
        out = client.draft(
            source_text=source_text,
            target_lang=target_lang,
            language_name=lang_name,
            tone="",
            glossary_hits={},  # baseline has no glossary tool
            forbidden_terms=[],
        )
        return out.content, out.neurons

    if chat_llm is None:
        raise LLMServiceError("Baseline chat client not initialized.")

    messages = [
        SystemMessage(
            content=(
                f"Translate this English UI/marketing string into {lang_name} ({target_lang}). "
                "Preserve template placeholders like {name}. "
                "Return ONLY the translated text with no quotes or explanations."
            )
        ),
        HumanMessage(content=source_text),
    ]

    last_exc: Exception | None = None
    for attempt in range(settings.llm_max_retries + 1):
        try:
            response = chat_llm.invoke(messages)
            content = response.content if isinstance(response.content, str) else str(response.content)
            return content.strip(), extract_usage_neurons(response)
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if any(m in msg for m in ("daily free allocation", "neurons", "quota", "402")):
                raise LLMQuotaError(
                    "Cloudflare Workers AI free daily neuron quota exceeded."
                ) from exc
            if attempt < settings.llm_max_retries and any(
                m in msg for m in ("429", "500", "502", "503", "504", "timeout", "connection")
            ):
                time.sleep(settings.llm_retry_base_seconds * (2**attempt))
                continue
            break
    raise LLMServiceError(f"Baseline request failed: {last_exc}") from last_exc


def evaluate_case_output(case: dict[str, Any], output_text: str) -> dict[str, Any]:
    """Score a translation output against objective assertions in eval_set.yaml."""
    check = check_translation(
        source_text=case["source_text"],
        translated_text=output_text,
        must_preserve_placeholders=case.get("must_preserve_placeholders"),
        must_include_terms=case.get("must_include_terms"),
        forbidden_terms=case.get("forbidden_terms"),
        max_length_ratio=case.get("max_length_ratio", 2.0),
    )
    return check.model_dump()


def run_eval(
    *,
    modes: list[str],
    settings: Settings,
    eval_path: Path = DEFAULT_EVAL_PATH,
    limit: int | None = None,
    llm_client: TranslationLLM | None = None,
) -> dict[str, Any]:
    """Execute requested eval modes and return structured summary + per-case records."""
    dataset = load_eval_dataset(path=eval_path, limit=limit)
    cases = dataset["cases"]

    client = llm_client or build_llm_client(settings)
    graph = build_graph(llm_client=client, settings=settings, checkpointer=MemorySaver())
    mock_baseline = MockLLMClient() if settings.use_mock_llm else None
    baseline_llm = (
        None
        if settings.use_mock_llm
        else ChatOpenAI(
            base_url=settings.cf_base_url,
            api_key=settings.cf_api_token,
            model=settings.cf_model,
            temperature=0.2,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
    )

    run_started = datetime.now(timezone.utc).isoformat()
    mode_results: dict[str, Any] = {}

    for mode in modes:
        records: list[dict[str, Any]] = []
        for case in cases:
            started = time.perf_counter()
            output_text = ""
            neurons = 0.0
            revision_count = 0
            review_passed: bool | None = None
            runtime_error: str | None = None

            try:
                if mode == "baseline":
                    output_text, neurons = _run_baseline_call(
                        case,
                        settings=settings,
                        mock_client=mock_baseline,
                        chat_llm=baseline_llm,
                    )
                elif mode == "graph":
                    thread_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
                    state = make_initial_state(
                        source_text=case["source_text"],
                        target_lang=case["target_lang"],
                        max_length_ratio=float(case.get("max_length_ratio", 2.0)),
                    )
                    result = graph.invoke(state, config={"configurable": {"thread_id": thread_id}})
                    output_text = result.get("draft", "")
                    neurons = float(result.get("usage_neurons", 0.0))
                    revision_count = int(result.get("revision_count", 0))
                    review = result.get("review") or {}
                    review_passed = review.get("passed") if review else None
                    runtime_error = result.get("error")
                else:
                    raise ValueError(f"Unsupported eval mode '{mode}'. Use 'baseline' or 'graph'.")
            except LLMError as exc:
                runtime_error = str(exc)

            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            checks = evaluate_case_output(case, output_text)
            record = {
                "id": case["id"],
                "target_lang": case["target_lang"],
                "category": case.get("category", ""),
                "source_text": case["source_text"],
                "output": output_text,
                "passed": bool(checks["passed"]) and runtime_error is None,
                "errors": checks["errors"],
                "missing_placeholders": checks["missing_placeholders"],
                "extra_placeholders": checks["extra_placeholders"],
                "missing_required_terms": checks["missing_required_terms"],
                "forbidden_term_hits": checks["forbidden_term_hits"],
                "length_ratio": checks["length_ratio"],
                "exceeded_max_length": checks["exceeded_max_length"],
                "revision_count": revision_count,
                "review_passed": review_passed,
                "latency_ms": latency_ms,
                "usage_neurons": round(neurons, 4),
                "error": runtime_error,
            }
            records.append(record)

        mode_results[mode] = {
            "summary": summarize_mode_results(records),
            "cases": records,
        }

    return {
        "run_timestamp_utc": run_started,
        "dataset_name": dataset["dataset_name"],
        "dataset_description": dataset["description"],
        "case_count": len(cases),
        "execution_mode": settings.mode,
        "model": client.model_name,
        "max_revisions": settings.max_revisions,
        "modes": mode_results,
    }


def upload_to_langsmith(eval_report: dict[str, Any], eval_path: Path = DEFAULT_EVAL_PATH) -> dict[str, Any]:
    """Upload the synthetic dataset and record summary experiment runs in LangSmith."""
    from langsmith import Client

    client = Client()
    dataset_name = eval_report["dataset_name"]
    full_dataset = load_eval_dataset(path=eval_path)

    # Create or reuse dataset idempotently.
    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=full_dataset["description"],
        )
        client.create_examples(
            inputs=[
                {
                    "id": c["id"],
                    "source_text": c["source_text"],
                    "target_lang": c["target_lang"],
                    "tone_note": c.get("tone_note", ""),
                }
                for c in full_dataset["cases"]
            ],
            outputs=[
                {
                    "must_preserve_placeholders": c.get("must_preserve_placeholders", []),
                    "must_include_terms": c.get("must_include_terms", []),
                    "forbidden_terms": c.get("forbidden_terms", []),
                    "max_length_ratio": c.get("max_length_ratio", 2.0),
                }
                for c in full_dataset["cases"]
            ],
            dataset_id=dataset.id,
        )

    # Map existing examples by case id so we can attach feedback + run outputs cleanly.
    examples = list(client.list_examples(dataset_id=dataset.id))
    example_by_id = {ex.inputs.get("id"): ex for ex in examples if isinstance(ex.inputs, dict)}

    uploaded: dict[str, Any] = {"dataset_name": dataset_name, "dataset_id": str(dataset.id), "experiments": {}}
    tag_ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    for mode, payload in eval_report["modes"].items():
        experiment_name = f"eval-{mode}-{tag_ts}"
        records_by_id = {r["id"]: r for r in payload["cases"]}
        target_examples = [example_by_id[cid] for cid in records_by_id if cid in example_by_id]

        def _predict(inputs: dict[str, Any], _map: dict[str, dict[str, Any]] = records_by_id) -> dict[str, Any]:
            rec = _map[inputs["id"]]
            return {
                "output": rec["output"],
                "revision_count": rec["revision_count"],
                "usage_neurons": rec["usage_neurons"],
                "latency_ms": rec["latency_ms"],
                "error": rec["error"],
            }

        def _objective_pass(outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: dict[str, Any], _map: dict[str, dict[str, Any]] = records_by_id) -> dict[str, Any]:
            rec = _map[inputs["id"]]
            return {
                "key": "objective_pass",
                "score": 1.0 if rec["passed"] else 0.0,
                "comment": "; ".join(rec["errors"]) if rec["errors"] else "all checks passed",
            }

        def _placeholders_ok(outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: dict[str, Any], _map: dict[str, dict[str, Any]] = records_by_id) -> dict[str, Any]:
            rec = _map[inputs["id"]]
            ok = not rec["missing_placeholders"] and not rec["extra_placeholders"]
            return {"key": "placeholders_ok", "score": 1.0 if ok else 0.0}

        def _terms_ok(outputs: dict[str, Any], reference_outputs: dict[str, Any], inputs: dict[str, Any], _map: dict[str, dict[str, Any]] = records_by_id) -> dict[str, Any]:
            rec = _map[inputs["id"]]
            ok = not rec["missing_required_terms"] and not rec["forbidden_term_hits"]
            return {"key": "glossary_terms_ok", "score": 1.0 if ok else 0.0}

        res = client.evaluate(
            _predict,
            data=target_examples,
            evaluators=[_objective_pass, _placeholders_ok, _terms_ok],
            experiment_prefix=experiment_name,
            max_concurrency=1,
            upload_results=True,
        )
        uploaded["experiments"][mode] = {
            "experiment_name": getattr(res, "experiment_name", experiment_name),
            "cases_uploaded": len(target_examples),
        }

    return uploaded


def _print_comparison(report: dict[str, Any]) -> None:
    print(f"\n=== Eval Report ({report['execution_mode']} | {report['model']} | n={report['case_count']}) ===")
    for mode, data in report["modes"].items():
        s = data["summary"]
        print(
            f"  [{mode:8s}] pass={s['passed_cases']}/{s['total_cases']} ({s['pass_rate']*100:.1f}%) | "
            f"placeholders={s['placeholder_pass_rate']*100:.1f}% | "
            f"terms={s['required_terms_pass_rate']*100:.1f}% | "
            f"forbidden_clean={s['forbidden_terms_clean_rate']*100:.1f}% | "
            f"len_ok={s['length_ok_rate']*100:.1f}% | "
            f"med={s['latency_ms']['median']}ms p95={s['latency_ms']['p95']}ms | "
            f"rev_avg={s['revisions']['avg']} | "
            f"neurons={s['usage_neurons']['total']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline vs. LangGraph translation eval.")
    parser.add_argument("--mock", action="store_true", help="Run with offline mock LLM (0 API calls).")
    parser.add_argument(
        "--mode",
        default="baseline,graph",
        help="Comma-separated modes to run: baseline, graph, or baseline,graph.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of eval cases (quota-safe smoke test).")
    parser.add_argument(
        "--upload-langsmith",
        action="store_true",
        help="Create/reuse LangSmith dataset and upload experiment results (live mode only).",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write JSON output to results/.")
    parser.add_argument("--output", default=None, help="Explicit output JSON path.")
    args = parser.parse_args()

    if args.mock:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    modes = [m.strip().lower() for m in args.mode.split(",") if m.strip()]
    settings = load_settings(force_mock=True if args.mock else None)
    report = run_eval(modes=modes, settings=settings, limit=args.limit)

    if args.upload_langsmith:
        if settings.use_mock_llm:
            print("Skipping LangSmith upload in --mock mode.")
        else:
            report["langsmith"] = upload_to_langsmith(report)

    _print_comparison(report)

    should_save = (not args.no_save) and (not args.mock or args.output is not None)
    if should_save:
        if args.output:
            out_path = Path(args.output)
        else:
            DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            out_path = DEFAULT_RESULTS_DIR / f"eval_{settings.mode}_{stamp}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved results -> {out_path}")


if __name__ == "__main__":
    main()
