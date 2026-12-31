"""FastAPI service exposing the LangGraph translation agent with structured JSON logs."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections import deque
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.config import Settings, load_settings
from src.graph import build_graph, make_initial_state
from src.llm import TranslationLLM, build_llm_client
from src.schemas import (
    DeterministicCheckResult,
    HealthResponse,
    ResumeRequest,
    ReviewResult,
    ThreadStateResponse,
    TranslateRequest,
    TranslateResponse,
)
from src.tools import check_translation, load_glossary, lookup_glossary

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON for clean container/cloud ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _get_logger() -> logging.Logger:
    logger = logging.getLogger("langgraph_translation_agent")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = _get_logger()


def _log_event(message: str, *, level: int = logging.INFO, **fields: Any) -> None:
    payload = {"request_id": request_id_ctx.get(), **fields}
    logger.log(level, message, extra={"fields": payload})


def _get_client_ip(request: Request) -> str:
    """Resolve client IP behind reverse proxies (e.g. Render's X-Forwarded-For)."""
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        return forwarded.split(",", 1)[0].strip() or "unknown"
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class TranslationRateLimiter:
    """In-memory per-IP/minute + global UTC-day limiter for LLM-calling endpoints.

    Note: Counters live in process memory on a single container, so restarts clear
    them. For multi-replica deployments, swap this for Redis/Upstash.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        per_ip_per_min: int = 5,
        daily_total: int = 100,
    ) -> None:
        self.enabled = enabled
        self.per_ip_per_min = per_ip_per_min
        self.daily_total = daily_total
        self._lock = threading.Lock()
        self._ip_hits: dict[str, deque[float]] = {}
        self._day_key: str = ""
        self._day_count: int = 0

    def _seconds_until_utc_midnight(self, now_dt: datetime) -> int:
        next_day = (now_dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return max(1, int((next_day - now_dt).total_seconds()))

    def check_and_record(self, client_ip: str) -> tuple[bool, str | None, int]:
        """Return (allowed, reason, retry_after_seconds)."""
        if not self.enabled:
            return True, None, 0

        now_mono = time.monotonic()
        now_dt = datetime.now(timezone.utc)
        today_key = now_dt.strftime("%Y-%m-%d")
        window_start = now_mono - 60.0

        with self._lock:
            # Reset daily counter at 00:00 UTC (matches Cloudflare's neuron reset).
            if self._day_key != today_key:
                self._day_key = today_key
                self._day_count = 0

            # Prune expired timestamps for this IP and periodically remove stale IPs.
            bucket = self._ip_hits.get(client_ip)
            if bucket is not None:
                while bucket and bucket[0] <= window_start:
                    bucket.popleft()
                if not bucket:
                    self._ip_hits.pop(client_ip, None)
                    bucket = None

            if len(self._ip_hits) > 1000:
                stale = [ip for ip, dq in self._ip_hits.items() if not dq or dq[-1] <= window_start]
                for ip in stale:
                    self._ip_hits.pop(ip, None)

            if self.daily_total > 0 and self._day_count >= self.daily_total:
                retry_after = self._seconds_until_utc_midnight(now_dt)
                return (
                    False,
                    f"Daily translation quota limit reached ({self.daily_total}/day UTC). Try again after 00:00 UTC.",
                    retry_after,
                )

            if self.per_ip_per_min > 0 and bucket is not None and len(bucket) >= self.per_ip_per_min:
                retry_after = max(1, int(60.0 - (now_mono - bucket[0])))
                return (
                    False,
                    f"Rate limit exceeded ({self.per_ip_per_min} requests/minute per IP).",
                    retry_after,
                )

            if bucket is None:
                bucket = deque()
                self._ip_hits[client_ip] = bucket
            bucket.append(now_mono)
            self._day_count += 1
            return True, None, 0


def _build_checks_payload(state: dict[str, Any]) -> DeterministicCheckResult | dict[str, Any]:
    """Recompute rich deterministic check details for the current draft when available."""
    source_text = state.get("source_text", "")
    draft = state.get("draft", "")
    if not source_text or not draft:
        errors = list(state.get("deterministic_errors") or [])
        return {
            "passed": len(errors) == 0,
            "errors": errors,
        }
    return check_translation(
        source_text=source_text,
        translated_text=draft,
        glossary_hits=state.get("glossary_hits", {}),
        forbidden_terms=state.get("forbidden_terms", []),
        max_length_ratio=state.get("max_length_ratio", 2.0),
    )


def _parse_review(raw_review: Any) -> ReviewResult | None:
    if raw_review is None:
        return None
    if isinstance(raw_review, ReviewResult):
        return raw_review
    if isinstance(raw_review, dict):
        return ReviewResult.model_validate(raw_review)
    return None


def _is_quota_or_llm_error(message: str | None) -> bool:
    if not message:
        return False
    lowered = message.lower()
    return any(
        marker in lowered
        for marker in ("cloudflare", "quota", "neuron", "rate limit", "llm", "429", "503", "api_token")
    )


def _thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _get_snapshot_or_404(graph: Any, thread_id: str) -> Any:
    snapshot = graph.get_state(_thread_config(thread_id))
    if not snapshot or not getattr(snapshot, "values", None):
        raise HTTPException(
            status_code=404,
            detail=f"Translation thread '{thread_id}' not found.",
        )
    return snapshot


def _is_awaiting_approval(snapshot: Any) -> bool:
    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
    return "human_approval" in next_nodes


def _build_translate_response(
    *,
    thread_id: str,
    state: dict[str, Any],
    awaiting_approval: bool,
) -> TranslateResponse:
    status = "awaiting_approval" if awaiting_approval else state.get("status", "done")
    return TranslateResponse(
        thread_id=thread_id,
        status=status,
        target_lang=state.get("target_lang", ""),
        draft=state.get("draft", ""),
        final_text=state.get("final_text"),
        review=_parse_review(state.get("review")),
        checks=_build_checks_payload(state),
        revision_count=int(state.get("revision_count", 0)),
        usage_neurons=float(state.get("usage_neurons", 0.0)),
        error=state.get("error"),
    )


def create_app(
    *,
    settings: Settings | None = None,
    llm_client: TranslationLLM | None = None,
    checkpointer: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or load_settings()
    client = llm_client or build_llm_client(cfg)
    saver = checkpointer if checkpointer is not None else MemorySaver()
    graph = build_graph(llm_client=client, settings=cfg, checkpointer=saver)

    api = FastAPI(
        title="LangGraph Translation Agent API",
        version="0.1.0",
        description=(
            "Multi-step translation agent built with LangGraph (blind review, deterministic "
            "guardrails, human-in-the-loop interrupt/resume), LangSmith tracing, and "
            "Cloudflare Workers AI (plus offline mock mode)."
        ),
    )

    api.state.settings = cfg
    api.state.graph = graph
    limiter = TranslationRateLimiter(
        enabled=cfg.rate_limit_enabled,
        per_ip_per_min=cfg.rate_limit_per_ip_per_min,
        daily_total=cfg.rate_limit_daily_total,
    )
    api.state.rate_limiter = limiter

    @api.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_ctx.set(req_id)
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            _log_event(
                "http_request",
                method=request.method,
                path=request.url.path,
                status_code=status_code,
                latency_ms=latency_ms,
                mode=cfg.mode,
            )
            request_id_ctx.reset(token)

    @api.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        _log_event(
            "unhandled_exception",
            level=logging.ERROR,
            path=request.url.path,
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            mode=cfg.mode,
            model=client.model_name,
        )

    @api.post("/translate", response_model=TranslateResponse, tags=["translation"])
    def start_translation(payload: TranslateRequest, request: Request) -> TranslateResponse:
        # Validate glossary_id and target_lang up front for clean 400 errors
        # before consuming rate-limit budget.
        try:
            load_glossary(glossary_id=payload.glossary_id)
            lookup_glossary(
                source_text=payload.text,
                target_lang=payload.target_lang,
                glossary_id=payload.glossary_id,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        client_ip = _get_client_ip(request)
        allowed, reason, retry_after = limiter.check_and_record(client_ip)
        if not allowed:
            _log_event(
                "rate_limited",
                level=logging.WARNING,
                path="/translate",
                retry_after=retry_after,
                reason=reason,
            )
            raise HTTPException(
                status_code=429,
                detail=reason,
                headers={"Retry-After": str(retry_after)},
            )

        thread_id = f"tr-{uuid.uuid4().hex[:12]}"
        initial_state = make_initial_state(
            source_text=payload.text,
            target_lang=payload.target_lang.strip().lower(),
            glossary_id=payload.glossary_id,
            max_length_ratio=payload.max_length_ratio,
        )

        started = time.perf_counter()
        result = graph.invoke(initial_state, config=_thread_config(thread_id))
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        error_msg = result.get("error")
        if error_msg or result.get("status") == "error":
            _log_event(
                "translation_error",
                level=logging.WARNING,
                thread_id=thread_id,
                target_lang=initial_state["target_lang"],
                latency_ms=latency_ms,
                error=error_msg,
            )
            http_status = 503 if _is_quota_or_llm_error(error_msg) else 500
            raise HTTPException(
                status_code=http_status,
                detail=error_msg or "Translation workflow failed.",
            )

        awaiting = "__interrupt__" in result
        response = _build_translate_response(
            thread_id=thread_id,
            state=result,
            awaiting_approval=awaiting,
        )
        _log_event(
            "translation_started",
            thread_id=thread_id,
            target_lang=response.target_lang,
            status=response.status,
            revision_count=response.revision_count,
            usage_neurons=response.usage_neurons,
            latency_ms=latency_ms,
            mode=cfg.mode,
        )
        return response

    @api.post(
        "/translate/{thread_id}/resume",
        response_model=TranslateResponse,
        tags=["translation"],
    )
    def resume_translation(thread_id: str, payload: ResumeRequest) -> TranslateResponse:
        snapshot = _get_snapshot_or_404(graph, thread_id)
        if not _is_awaiting_approval(snapshot):
            current_status = snapshot.values.get("status", "done")
            raise HTTPException(
                status_code=409,
                detail=f"Thread '{thread_id}' is not awaiting approval (current status: {current_status}).",
            )

        resume_payload = {
            "approved": payload.approved,
            "edited_text": payload.edited_text,
            "reviewer_note": payload.reviewer_note,
        }
        started = time.perf_counter()
        result = graph.invoke(Command(resume=resume_payload), config=_thread_config(thread_id))
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        response = _build_translate_response(
            thread_id=thread_id,
            state=result,
            awaiting_approval="__interrupt__" in result,
        )
        _log_event(
            "translation_resumed",
            thread_id=thread_id,
            approved=payload.approved,
            edited=bool(payload.edited_text and payload.edited_text.strip()),
            status=response.status,
            latency_ms=latency_ms,
            mode=cfg.mode,
        )
        return response

    @api.get(
        "/translate/{thread_id}",
        response_model=ThreadStateResponse,
        tags=["translation"],
    )
    def get_translation_state(thread_id: str) -> ThreadStateResponse:
        snapshot = _get_snapshot_or_404(graph, thread_id)
        values = dict(snapshot.values)
        awaiting = _is_awaiting_approval(snapshot)
        status = "awaiting_approval" if awaiting else values.get("status", "done")
        return ThreadStateResponse(
            thread_id=thread_id,
            status=status,
            source_text=values.get("source_text", ""),
            target_lang=values.get("target_lang", ""),
            glossary_id=values.get("glossary_id", "default"),
            glossary_hits=values.get("glossary_hits", {}),
            draft=values.get("draft", ""),
            final_text=values.get("final_text"),
            review=_parse_review(values.get("review")),
            checks=_build_checks_payload(values),
            revision_count=int(values.get("revision_count", 0)),
            revision_history=list(values.get("revision_history") or []),
            awaiting_approval=awaiting,
            usage_neurons=float(values.get("usage_neurons", 0.0)),
            error=values.get("error"),
        )

    return api


app = create_app()
