"""LLM client abstraction: Cloudflare Workers AI (OpenAI-compatible) + offline mock."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import Settings
from src.schemas import ReviewResult


class LLMError(RuntimeError):
    """Base error for LLM call failures."""


class LLMQuotaError(LLMError):
    """Raised when Cloudflare Workers AI daily neuron quota is exhausted."""


class LLMServiceError(LLMError):
    """Raised when the LLM provider fails after bounded retries."""


@dataclass
class LLMCallOutput:
    """Normalized text + neuron usage returned by a single LLM step."""

    content: str
    neurons: float = 0.0


class TranslationLLM(Protocol):
    """Protocol implemented by both CloudflareLLMClient and MockLLMClient."""

    mode: str
    model_name: str

    def draft(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
    ) -> LLMCallOutput: ...

    def revise(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
        previous_draft: str,
        issues: list[str],
    ) -> LLMCallOutput: ...

    def review(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        draft: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
        deterministic_errors: list[str],
    ) -> tuple[ReviewResult, float]: ...


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_OBJ_RE = re.compile(r"(\{.*\})", re.DOTALL)


def extract_usage_neurons(response: Any) -> float:
    """Read usage.neurons from Cloudflare Workers AI metadata when present."""
    meta = getattr(response, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") or meta.get("usage") or {}
    neurons = token_usage.get("neurons")
    if isinstance(neurons, (int, float)):
        return float(neurons)
    # Also check raw nested dicts if OpenAI wrapper nests usage differently.
    extra = getattr(response, "usage_metadata", None) or {}
    if isinstance(extra, dict) and isinstance(extra.get("neurons"), (int, float)):
        return float(extra["neurons"])
    return 0.0


def parse_review_json(raw_text: str) -> ReviewResult:
    """Parse ReviewResult JSON from an LLM response, tolerating code fences."""
    cleaned = raw_text.strip()
    match = _CODE_FENCE_RE.search(cleaned) or _JSON_OBJ_RE.search(cleaned)
    candidate = match.group(1) if match else cleaned

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return ReviewResult(
            passed=False,
            issues=[f"Reviewer returned non-JSON output: {cleaned[:160]}"],
            suggested_fix=None,
        )

    if not isinstance(payload, dict):
        return ReviewResult(
            passed=False,
            issues=["Reviewer returned JSON that was not an object."],
            suggested_fix=None,
        )

    passed = bool(payload.get("passed", False))
    raw_issues = payload.get("issues", [])
    issues = [str(item) for item in raw_issues] if isinstance(raw_issues, list) else [str(raw_issues)]
    suggested_fix = payload.get("suggested_fix")
    if suggested_fix is not None and not isinstance(suggested_fix, str):
        suggested_fix = str(suggested_fix)

    return ReviewResult(passed=passed, issues=issues, suggested_fix=suggested_fix)


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    quota_markers = (
        "daily free allocation",
        "neurons",
        "quota",
        "limit exceeded",
        "exceeded your",
        "402",
    )
    return any(marker in msg for marker in quota_markers)


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    transient_markers = ("429", "rate limit", "500", "502", "503", "504", "timeout", "timed out", "connection")
    return any(marker in msg for marker in transient_markers)


def _format_glossary_block(glossary_hits: dict[str, str], forbidden_terms: list[str]) -> str:
    lines: list[str] = []
    if glossary_hits:
        lines.append("Required glossary / brand terms (MUST appear exactly as mapped):")
        for src_term, target_term in glossary_hits.items():
            lines.append(f"  - {src_term} -> {target_term}")
    else:
        lines.append("Required glossary / brand terms: (none matched)")

    if forbidden_terms:
        lines.append(f"Forbidden mistranslations (NEVER use): {', '.join(forbidden_terms)}")
    return "\n".join(lines)


class CloudflareLLMClient:
    """Calls Cloudflare Workers AI via the OpenAI-compatible ChatOpenAI client."""

    mode = "live"

    def __init__(self, settings: Settings) -> None:
        if not settings.cf_account_id or not settings.cf_api_token:
            raise LLMServiceError(
                "Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN for live mode. "
                "Fill .env or run with USE_MOCK_LLM=true."
            )
        self.settings = settings
        self.model_name = settings.cf_model
        # Use separate temperatures: low for deterministic review, slight creativity for drafting.
        self._draft_llm = ChatOpenAI(
            base_url=settings.cf_base_url,
            api_key=settings.cf_api_token,
            model=settings.cf_model,
            temperature=0.2,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # retries handled explicitly below for clear quota/error mapping
        )
        self._review_llm = ChatOpenAI(
            base_url=settings.cf_base_url,
            api_key=settings.cf_api_token,
            model=settings.cf_model,
            temperature=0.0,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

    def _invoke_with_retries(self, llm: ChatOpenAI, messages: list[Any]) -> LLMCallOutput:
        last_exc: Exception | None = None
        attempts = self.settings.llm_max_retries + 1

        for attempt in range(attempts):
            try:
                response = llm.invoke(messages)
                content = response.content if isinstance(response.content, str) else str(response.content)
                return LLMCallOutput(content=content.strip(), neurons=extract_usage_neurons(response))
            except Exception as exc:
                last_exc = exc
                if _is_quota_error(exc):
                    raise LLMQuotaError(
                        "Cloudflare Workers AI free daily neuron quota exceeded. "
                        "Wait for 00:00 UTC reset or switch to USE_MOCK_LLM=true."
                    ) from exc
                if attempt < attempts - 1 and _is_transient_error(exc):
                    sleep_for = self.settings.llm_retry_base_seconds * (2**attempt)
                    time.sleep(sleep_for)
                    continue
                break

        raise LLMServiceError(f"Cloudflare Workers AI request failed: {last_exc}") from last_exc

    def draft(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
    ) -> LLMCallOutput:
        glossary_block = _format_glossary_block(glossary_hits, forbidden_terms)
        messages = [
            SystemMessage(
                content=(
                    f"You are a senior SaaS localization translator translating English into "
                    f"{language_name} ({target_lang}).\n"
                    f"Tone rule: {tone or 'Clear, natural SaaS tone.'}\n"
                    "Hard rules:\n"
                    "1. Preserve every {placeholder} verbatim without translating or dropping it.\n"
                    "2. Follow every required glossary and do-not-translate term exactly.\n"
                    "3. Never use any forbidden mistranslation.\n"
                    "4. Return ONLY the translated text with no quotes, explanations, or markdown."
                )
            ),
            HumanMessage(
                content=f"{glossary_block}\n\nSource text:\n{source_text}"
            ),
        ]
        return self._invoke_with_retries(self._draft_llm, messages)

    def revise(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
        previous_draft: str,
        issues: list[str],
    ) -> LLMCallOutput:
        glossary_block = _format_glossary_block(glossary_hits, forbidden_terms)
        issue_lines = "\n".join(f"- {issue}" for issue in issues) or "- General quality improvement"
        messages = [
            SystemMessage(
                content=(
                    f"You are revising a {language_name} ({target_lang}) SaaS translation to fix specific issues.\n"
                    f"Tone rule: {tone or 'Clear, natural SaaS tone.'}\n"
                    "Return ONLY the corrected translated text with no quotes, explanations, or markdown."
                )
            ),
            HumanMessage(
                content=(
                    f"{glossary_block}\n\n"
                    f"Source text:\n{source_text}\n\n"
                    f"Previous draft:\n{previous_draft}\n\n"
                    f"Issues to fix:\n{issue_lines}"
                )
            ),
        ]
        return self._invoke_with_retries(self._draft_llm, messages)

    def review(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        draft: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
        deterministic_errors: list[str],
    ) -> tuple[ReviewResult, float]:
        # Blind reviewer sees source, target rules, draft, and objective errors ONLY
        # (never sees the drafter's reasoning or prior conversation history).
        glossary_block = _format_glossary_block(glossary_hits, forbidden_terms)
        det_block = (
            "\n".join(f"- {err}" for err in deterministic_errors)
            if deterministic_errors
            else "(none)"
        )
        messages = [
            SystemMessage(
                content=(
                    f"You are an independent blind QA reviewer for English -> {language_name} ({target_lang}) "
                    "SaaS translations. You have NOT seen any drafter notes.\n"
                    "Check accuracy, tone, placeholders, glossary adherence, and forbidden terms.\n"
                    "Respond with STRICT JSON only in this exact schema:\n"
                    '{"passed": true, "issues": [], "suggested_fix": null}'
                )
            ),
            HumanMessage(
                content=(
                    f"Tone rule: {tone or 'Clear, natural SaaS tone.'}\n"
                    f"{glossary_block}\n\n"
                    f"Deterministic checker errors:\n{det_block}\n\n"
                    f"Source text:\n{source_text}\n\n"
                    f"Candidate translation:\n{draft}"
                )
            ),
        ]
        out = self._invoke_with_retries(self._review_llm, messages)
        return parse_review_json(out.content), out.neurons


class MockLLMClient:
    """Deterministic offline mock client for tests, CI, and --mock smoke runs (0 API calls)."""

    mode = "mock"
    model_name = "mock-deterministic-v1"

    _PREFIX = {
        "de": "[DE]",
        "fr": "[FR]",
        "hi": "[HI]",
    }

    def _synthesize(
        self,
        *,
        source_text: str,
        target_lang: str,
        glossary_hits: dict[str, str],
    ) -> str:
        text = source_text
        # Apply longest-first deterministic term replacement so placeholders stay intact.
        for src_term in sorted(glossary_hits.keys(), key=len, reverse=True):
            target_term = glossary_hits[src_term]
            if src_term == target_term:
                continue
            pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(src_term)}(?![A-Za-z0-9])", re.IGNORECASE)
            text = pattern.sub(target_term, text)
        prefix = self._PREFIX.get(target_lang.lower(), f"[{target_lang.upper()}]")
        return f"{prefix} {text}"

    def draft(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
    ) -> LLMCallOutput:
        return LLMCallOutput(
            content=self._synthesize(
                source_text=source_text,
                target_lang=target_lang,
                glossary_hits=glossary_hits,
            ),
            neurons=0.0,
        )

    def revise(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
        previous_draft: str,
        issues: list[str],
    ) -> LLMCallOutput:
        return LLMCallOutput(
            content=self._synthesize(
                source_text=source_text,
                target_lang=target_lang,
                glossary_hits=glossary_hits,
            ),
            neurons=0.0,
        )

    def review(
        self,
        *,
        source_text: str,
        target_lang: str,
        language_name: str,
        tone: str,
        draft: str,
        glossary_hits: dict[str, str],
        forbidden_terms: list[str],
        deterministic_errors: list[str],
    ) -> tuple[ReviewResult, float]:
        if deterministic_errors:
            return (
                ReviewResult(
                    passed=False,
                    issues=list(deterministic_errors),
                    suggested_fix=self._synthesize(
                        source_text=source_text,
                        target_lang=target_lang,
                        glossary_hits=glossary_hits,
                    ),
                ),
                0.0,
            )
        return ReviewResult(passed=True, issues=[], suggested_fix=None), 0.0


def build_llm_client(settings: Settings) -> TranslationLLM:
    """Return the configured mock or live Cloudflare Workers AI LLM client."""
    if settings.use_mock_llm:
        return MockLLMClient()
    return CloudflareLLMClient(settings)
