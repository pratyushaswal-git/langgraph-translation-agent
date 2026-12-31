"""Glossary lookup and deterministic translation guardrail tools."""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from src.schemas import DeterministicCheckResult

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOSSARY_PATH = REPO_ROOT / "data" / "glossary.json"

# Matches named template placeholders like {name}, {billing_date}, {count}.
PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


def extract_placeholders(text: str) -> list[str]:
    """Return all template placeholders found in text, preserving duplicates."""
    return PLACEHOLDER_RE.findall(text)


@lru_cache(maxsize=4)
def _load_glossary_file(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_glossary(
    glossary_id: str = "default",
    path: Path = DEFAULT_GLOSSARY_PATH,
) -> dict[str, Any]:
    """Load a named glossary section from disk."""
    data = _load_glossary_file(str(path.resolve()))
    if glossary_id not in data:
        available = ", ".join(sorted(data.keys()))
        raise KeyError(f"Unknown glossary_id '{glossary_id}'. Available: {available}")
    return data[glossary_id]


def get_supported_languages(
    glossary_id: str = "default",
    path: Path = DEFAULT_GLOSSARY_PATH,
) -> list[str]:
    """Return sorted ISO language codes defined in the glossary."""
    glossary = load_glossary(glossary_id=glossary_id, path=path)
    return sorted(glossary.get("languages", {}).keys())


def _term_pattern(term: str) -> re.Pattern[str]:
    """Compile a case-insensitive boundary-aware regex for ASCII terms."""
    escaped = re.escape(term)
    if term.isascii() and term[0].isalnum() and term[-1].isalnum():
        return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


def lookup_glossary(
    source_text: str,
    target_lang: str,
    glossary_id: str = "default",
    path: Path = DEFAULT_GLOSSARY_PATH,
) -> dict[str, Any]:
    """Find glossary terms and do-not-translate brand terms present in source_text.

    Returns:
        dict with keys: language_name, tone, hits (source_term -> required_target),
        and forbidden_terms (list of disallowed mistranslations for matched brands).
    """
    glossary = load_glossary(glossary_id=glossary_id, path=path)
    lang_code = target_lang.strip().lower()
    languages = glossary.get("languages", {})
    if lang_code not in languages:
        available = ", ".join(sorted(languages.keys()))
        raise ValueError(f"Unsupported target_lang '{target_lang}'. Available: {available}")

    lang_cfg = languages[lang_code]
    do_not_translate: list[str] = glossary.get("do_not_translate", [])
    translated_terms: dict[str, str] = lang_cfg.get("terms", {})
    forbidden_map: dict[str, list[str]] = lang_cfg.get("forbidden_terms", {})

    hits: dict[str, str] = {}
    forbidden_terms: list[str] = []

    # Match longer phrases first so 'API key' is captured distinctly from 'API'.
    candidates: list[tuple[str, str]] = [
        *((term, target) for term, target in translated_terms.items()),
        *((brand, brand) for brand in do_not_translate),
    ]
    candidates.sort(key=lambda item: len(item[0]), reverse=True)

    # Strip {placeholders} before matching so a token like {workspace}
    # does not trigger a glossary requirement for the literal word 'workspace'.
    searchable_text = PLACEHOLDER_RE.sub(" ", source_text)

    for src_term, expected_target in candidates:
        if _term_pattern(src_term).search(searchable_text):
            hits[src_term] = expected_target
            for bad_variant in forbidden_map.get(src_term, []):
                if bad_variant not in forbidden_terms:
                    forbidden_terms.append(bad_variant)

    # Also skip standalone 'API' hit when 'API key' already matched to avoid noisy duplicates
    # if the target term itself already contains 'API'.
    if "API key" in hits and "API" in hits:
        if "api" in hits["API key"].lower():
            hits.pop("API", None)

    return {
        "language_name": lang_cfg.get("name", lang_code),
        "tone": lang_cfg.get("tone", ""),
        "hits": hits,
        "forbidden_terms": forbidden_terms,
    }


def check_translation(
    source_text: str,
    translated_text: str,
    *,
    glossary_hits: dict[str, str] | None = None,
    forbidden_terms: list[str] | None = None,
    must_preserve_placeholders: list[str] | None = None,
    must_include_terms: list[str] | None = None,
    max_length_ratio: float | None = 2.0,
) -> DeterministicCheckResult:
    """Run deterministic guardrails on a candidate translation.

    Note: required-term matching is a simple case-insensitive substring check.
    That keeps checks fast and transparent, though it will not catch irregular
    morphological stems across languages.
    """
    errors: list[str] = []
    missing_placeholders: list[str] = []
    extra_placeholders: list[str] = []
    missing_required_terms: list[str] = []
    forbidden_term_hits: list[str] = []

    cleaned_src = source_text.strip()
    cleaned_dst = translated_text.strip()

    if not cleaned_dst:
        return DeterministicCheckResult(
            passed=False,
            errors=["Translation is empty."],
            length_ratio=0.0,
        )

    # 1. Placeholder preservation (multiset comparison catches dropped/duplicated tokens).
    expected_ph = (
        list(must_preserve_placeholders)
        if must_preserve_placeholders is not None
        else extract_placeholders(cleaned_src)
    )
    actual_ph = extract_placeholders(cleaned_dst)
    expected_counts = Counter(expected_ph)
    actual_counts = Counter(actual_ph)

    for ph, count in (expected_counts - actual_counts).items():
        missing_placeholders.extend([ph] * count)
    for ph, count in (actual_counts - expected_counts).items():
        extra_placeholders.extend([ph] * count)

    if missing_placeholders:
        errors.append(f"Missing placeholder(s): {', '.join(missing_placeholders)}")
    if extra_placeholders:
        errors.append(f"Unexpected placeholder(s): {', '.join(extra_placeholders)}")

    # 2. Required glossary / brand terms.
    required_terms: list[str] = []
    if glossary_hits:
        required_terms.extend(glossary_hits.values())
    if must_include_terms:
        for term in must_include_terms:
            if term not in required_terms:
                required_terms.append(term)

    lower_dst = cleaned_dst.lower()
    for term in required_terms:
        if term.lower() not in lower_dst:
            missing_required_terms.append(term)

    if missing_required_terms:
        errors.append(f"Missing required glossary/brand term(s): {', '.join(missing_required_terms)}")

    # 3. Forbidden mistranslations.
    for bad in forbidden_terms or []:
        if _term_pattern(bad).search(cleaned_dst):
            forbidden_term_hits.append(bad)

    if forbidden_term_hits:
        errors.append(f"Forbidden translation(s) found: {', '.join(forbidden_term_hits)}")

    # 4. Length ratio check (relative to source character length).
    length_ratio = round(len(cleaned_dst) / max(len(cleaned_src), 1), 2)
    exceeded_max_length = False
    if max_length_ratio is not None and length_ratio > max_length_ratio:
        exceeded_max_length = True
        errors.append(
            f"Translation length ratio {length_ratio} exceeds max {max_length_ratio}."
        )

    return DeterministicCheckResult(
        passed=len(errors) == 0,
        errors=errors,
        missing_placeholders=missing_placeholders,
        extra_placeholders=extra_placeholders,
        missing_required_terms=missing_required_terms,
        forbidden_term_hits=forbidden_term_hits,
        length_ratio=length_ratio,
        exceeded_max_length=exceeded_max_length,
    )


@tool
def glossary_lookup_tool(
    source_text: str,
    target_lang: str,
    glossary_id: str = "default",
) -> dict[str, Any]:
    """Look up required brand terms, glossary entries, and tone rules for a source string."""
    return lookup_glossary(source_text=source_text, target_lang=target_lang, glossary_id=glossary_id)


@tool
def check_placeholders_tool(
    source_text: str,
    translated_text: str,
    glossary_hits: dict[str, str] | None = None,
    forbidden_terms: list[str] | None = None,
    max_length_ratio: float = 2.0,
) -> dict[str, Any]:
    """Validate that placeholders, required glossary terms, and length limits are preserved."""
    result = check_translation(
        source_text=source_text,
        translated_text=translated_text,
        glossary_hits=glossary_hits,
        forbidden_terms=forbidden_terms,
        max_length_ratio=max_length_ratio,
    )
    return result.model_dump()
