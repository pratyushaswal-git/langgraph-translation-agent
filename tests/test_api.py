"""Offline FastAPI TestClient tests for all translation API endpoints."""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.config import Settings
from src.llm import LLMCallOutput, LLMQuotaError, MockLLMClient
from src.schemas import ReviewResult


def _mock_settings(
    *,
    rate_limit_enabled: bool = True,
    rate_limit_per_ip_per_min: int = 5,
    rate_limit_daily_total: int = 100,
) -> Settings:
    return Settings(
        use_mock_llm=True,
        cf_account_id="",
        cf_api_token="",
        cf_model="mock-deterministic-v1",
        langsmith_tracing=False,
        langsmith_project="test",
        langsmith_endpoint="https://aws.api.smith.langchain.com",
        max_revisions=2,
        rate_limit_enabled=rate_limit_enabled,
        rate_limit_per_ip_per_min=rate_limit_per_ip_per_min,
        rate_limit_daily_total=rate_limit_daily_total,
    )


def _client(llm_client=None, settings: Settings | None = None) -> TestClient:
    app = create_app(
        settings=settings or _mock_settings(),
        llm_client=llm_client or MockLLMClient(),
        checkpointer=MemorySaver(),
    )
    return TestClient(app)


class _QuotaFailingLLM:
    mode = "live"
    model_name = "test-quota-model"

    def draft(self, **kwargs) -> LLMCallOutput:
        raise LLMQuotaError("Cloudflare Workers AI free daily neuron quota exceeded.")

    def revise(self, **kwargs) -> LLMCallOutput:
        raise LLMQuotaError("Cloudflare Workers AI free daily neuron quota exceeded.")

    def review(self, **kwargs) -> tuple[ReviewResult, float]:
        raise LLMQuotaError("Cloudflare Workers AI free daily neuron quota exceeded.")


def test_health_and_request_id_header() -> None:
    client = _client()
    res = client.get("/health", headers={"X-Request-ID": "req-123"})
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "req-123"
    assert res.json() == {
        "status": "ok",
        "mode": "mock",
        "model": "mock-deterministic-v1",
    }

    auto_res = client.get("/health")
    assert auto_res.status_code == 200
    assert len(auto_res.headers["X-Request-ID"]) > 0


def test_translate_get_state_and_resume_approve() -> None:
    client = _client()
    start = client.post(
        "/translate",
        json={
            "text": "Welcome to Northstar Cloud, {name}. Your workspace is ready.",
            "target_lang": "de",
        },
    )
    assert start.status_code == 200
    body = start.json()
    thread_id = body["thread_id"]
    assert thread_id.startswith("tr-")
    assert body["status"] == "awaiting_approval"
    assert body["target_lang"] == "de"
    assert "{name}" in body["draft"]
    assert "Northstar Cloud" in body["draft"]
    assert "Arbeitsbereich" in body["draft"]
    assert body["final_text"] is None
    assert body["review"]["passed"] is True
    assert body["checks"]["passed"] is True

    state_res = client.get(f"/translate/{thread_id}")
    assert state_res.status_code == 200
    state_body = state_res.json()
    assert state_body["awaiting_approval"] is True
    assert state_body["status"] == "awaiting_approval"
    assert len(state_body["revision_history"]) == 1
    assert state_body["glossary_hits"]["workspace"] == "Arbeitsbereich"

    resume = client.post(
        f"/translate/{thread_id}/resume",
        json={"approved": True, "reviewer_note": "looks good"},
    )
    assert resume.status_code == 200
    resumed_body = resume.json()
    assert resumed_body["status"] == "approved"
    assert resumed_body["final_text"] == body["draft"]

    # Resuming an already-approved thread returns 409 Conflict.
    second_resume = client.post(
        f"/translate/{thread_id}/resume",
        json={"approved": False},
    )
    assert second_resume.status_code == 409


def test_resume_with_edit_and_reject() -> None:
    client = _client()

    edit_start = client.post(
        "/translate",
        json={"text": "Deploy now", "target_lang": "fr"},
    )
    edit_id = edit_start.json()["thread_id"]
    edit_res = client.post(
        f"/translate/{edit_id}/resume",
        json={"approved": True, "edited_text": "Déployer maintenant"},
    )
    assert edit_res.status_code == 200
    assert edit_res.json()["status"] == "approved"
    assert edit_res.json()["final_text"] == "Déployer maintenant"

    reject_start = client.post(
        "/translate",
        json={"text": "Deploy now", "target_lang": "hi"},
    )
    reject_id = reject_start.json()["thread_id"]
    reject_res = client.post(
        f"/translate/{reject_id}/resume",
        json={"approved": False, "reviewer_note": "tone mismatch"},
    )
    assert reject_res.status_code == 200
    assert reject_res.json()["status"] == "rejected"
    assert reject_res.json()["final_text"] is None


def test_validation_and_not_found_errors() -> None:
    client = _client()

    bad_lang = client.post("/translate", json={"text": "Hello", "target_lang": "es"})
    assert bad_lang.status_code == 400
    assert "Unsupported target_lang" in bad_lang.json()["detail"]

    bad_glossary = client.post(
        "/translate",
        json={"text": "Hello", "target_lang": "de", "glossary_id": "unknown"},
    )
    assert bad_glossary.status_code == 400
    assert "Unknown glossary_id" in bad_glossary.json()["detail"]

    empty_text = client.post("/translate", json={"text": "", "target_lang": "de"})
    assert empty_text.status_code == 422

    missing_get = client.get("/translate/tr-doesnotexist")
    assert missing_get.status_code == 404

    missing_resume = client.post("/translate/tr-doesnotexist/resume", json={"approved": True})
    assert missing_resume.status_code == 404


def test_quota_error_returns_503() -> None:
    client = _client(llm_client=_QuotaFailingLLM())
    res = client.post(
        "/translate",
        json={"text": "Welcome to Northstar Cloud.", "target_lang": "de"},
    )
    assert res.status_code == 503
    assert "quota" in res.json()["detail"].lower()


def test_structured_json_logging_emitted(caplog) -> None:
    client = _client()
    api_logger = logging.getLogger("langgraph_translation_agent")
    api_logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="langgraph_translation_agent"):
            res = client.get("/health", headers={"X-Request-ID": "req-log-check"})
            assert res.status_code == 200
        # Confirm formatter produces valid JSON with request_id and expected fields.
        handler_formatter = api_logger.handlers[0].formatter
        rendered = [json.loads(handler_formatter.format(rec)) for rec in caplog.records]
        http_logs = [entry for entry in rendered if entry.get("message") == "http_request"]
        assert len(http_logs) >= 1
        assert http_logs[-1]["path"] == "/health"
        assert http_logs[-1]["status_code"] == 200
        assert http_logs[-1]["request_id"] == "req-log-check"
        assert "latency_ms" in http_logs[-1]
    finally:
        api_logger.propagate = False


def test_per_ip_rate_limit_returns_429_and_isolates_ips() -> None:
    client = _client(settings=_mock_settings(rate_limit_per_ip_per_min=2, rate_limit_daily_total=10))
    payload = {"text": "Deploy now", "target_lang": "de"}

    assert client.post("/translate", json=payload, headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 200
    assert client.post("/translate", json=payload, headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 200

    blocked = client.post("/translate", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert "per IP" in blocked.json()["detail"]

    # A different IP still succeeds, and /health is never rate-limited.
    assert client.post("/translate", json=payload, headers={"X-Forwarded-For": "203.0.113.20"}).status_code == 200
    assert client.get("/health", headers={"X-Forwarded-For": "203.0.113.10"}).status_code == 200


def test_global_daily_rate_limit_blocks_across_ips() -> None:
    client = _client(settings=_mock_settings(rate_limit_per_ip_per_min=10, rate_limit_daily_total=2))
    payload = {"text": "Deploy now", "target_lang": "fr"}

    first = client.post("/translate", json=payload, headers={"X-Forwarded-For": "198.51.100.1"})
    second = client.post("/translate", json=payload, headers={"X-Forwarded-For": "198.51.100.2"})
    assert first.status_code == 200
    assert second.status_code == 200

    third = client.post("/translate", json=payload, headers={"X-Forwarded-For": "198.51.100.3"})
    assert third.status_code == 429
    assert int(third.headers["Retry-After"]) >= 1
    assert "Daily" in third.json()["detail"]

    # Resuming an already-paused thread makes 0 LLM calls so it stays allowed.
    tid = first.json()["thread_id"]
    resumed = client.post(f"/translate/{tid}/resume", json={"approved": True})
    assert resumed.status_code == 200
