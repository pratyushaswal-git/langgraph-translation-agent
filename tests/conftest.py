"""Pytest fixtures keeping all automated tests strictly offline ($0, 0 network calls)."""

import os

os.environ["USE_MOCK_LLM"] = "true"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
