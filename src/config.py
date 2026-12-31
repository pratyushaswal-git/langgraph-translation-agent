"""Environment configuration for the LangGraph Translation Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    use_mock_llm: bool
    cf_account_id: str
    cf_api_token: str
    cf_model: str
    langsmith_tracing: bool
    langsmith_project: str
    langsmith_endpoint: str
    max_revisions: int = 2
    llm_max_retries: int = 2
    llm_retry_base_seconds: float = 0.75
    llm_timeout_seconds: float = 30.0
    rate_limit_enabled: bool = True
    rate_limit_per_ip_per_min: int = 5
    rate_limit_daily_total: int = 100

    @property
    def cf_base_url(self) -> str:
        return f"https://api.cloudflare.com/client/v4/accounts/{self.cf_account_id}/ai/v1"

    @property
    def mode(self) -> str:
        return "mock" if self.use_mock_llm else "live"

    @property
    def active_model(self) -> str:
        return "mock-deterministic-v1" if self.use_mock_llm else self.cf_model


def load_settings(*, force_mock: bool | None = None) -> Settings:
    """Load settings from current environment (reads .env via python-dotenv)."""
    load_dotenv(override=False)
    use_mock = _parse_bool(os.getenv("USE_MOCK_LLM"), default=True)
    if force_mock is not None:
        use_mock = force_mock

    return Settings(
        use_mock_llm=use_mock,
        cf_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        cf_api_token=os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
        cf_model=os.getenv("CF_MODEL", "@cf/meta/llama-3.1-8b-instruct").strip(),
        langsmith_tracing=_parse_bool(os.getenv("LANGSMITH_TRACING"), default=False),
        langsmith_project=(
            os.getenv("LANGSMITH_PROJECT")
            or os.getenv("LANGSMITH_AGENT_ID")
            or "langgraph-translation-agent"
        ).strip(),
        langsmith_endpoint=os.getenv("LANGSMITH_ENDPOINT", "https://aws.api.smith.langchain.com").strip(),
        max_revisions=int(os.getenv("MAX_REVISIONS", "2")),
        rate_limit_enabled=_parse_bool(os.getenv("RATE_LIMIT_ENABLED"), default=True),
        rate_limit_per_ip_per_min=max(0, int(os.getenv("RATE_LIMIT_PER_IP_PER_MIN", "5"))),
        rate_limit_daily_total=max(0, int(os.getenv("RATE_LIMIT_DAILY_TOTAL", "100"))),
    )
