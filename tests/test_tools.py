"""Offline unit tests for glossary lookup, deterministic checks, and eval dataset."""

from pathlib import Path

import pytest
import yaml

from src.schemas import DeterministicCheckResult, ReviewResult
from src.tools import (
    check_translation,
    extract_placeholders,
    get_supported_languages,
    lookup_glossary,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_supported_languages() -> None:
    assert get_supported_languages() == ["de", "fr", "hi"]


def test_extract_placeholders_preserves_duplicates() -> None:
    text = "Hello {name}, {name}! Resetting {workspace} in {days} days."
    assert extract_placeholders(text) == ["{name}", "{name}", "{workspace}", "{days}"]


def test_lookup_glossary_matches_brand_and_terms_german() -> None:
    result = lookup_glossary("Welcome to Northstar Cloud. Rotate your API key.", "de")
    assert result["language_name"] == "German"
    assert result["hits"]["Northstar Cloud"] == "Northstar Cloud"
    assert result["hits"]["API key"] == "API-Schlüssel"
    assert "API" not in result["hits"]  # deduplicated when 'API key' matched
    assert "Nordstern-Cloud" in result["forbidden_terms"]


def test_lookup_glossary_word_boundary_avoids_false_api_match() -> None:
    result = lookup_glossary("Your capital city is great.", "fr")
    assert "API" not in result["hits"]


def test_lookup_glossary_ignores_placeholder_names() -> None:
    result = lookup_glossary("Rotate your API key to keep {workspace} secure.", "de")
    assert "API key" in result["hits"]
    assert "workspace" not in result["hits"]


def test_lookup_glossary_raises_for_unknown_language() -> None:
    with pytest.raises(ValueError, match="Unsupported target_lang"):
        lookup_glossary("Hello", "es")


def test_lookup_glossary_raises_for_unknown_glossary_id() -> None:
    with pytest.raises(KeyError, match="Unknown glossary_id"):
        lookup_glossary("Hello", "de", glossary_id="missing")


def test_check_translation_passes_valid_german() -> None:
    src = "Welcome to Northstar Cloud, {name}. Your workspace is ready."
    dst = "Willkommen bei Northstar Cloud, {name}. Ihr Arbeitsbereich ist bereit."
    res = check_translation(
        src,
        dst,
        glossary_hits={"Northstar Cloud": "Northstar Cloud", "workspace": "Arbeitsbereich"},
        forbidden_terms=["Nordstern-Cloud", "Nordstern"],
        max_length_ratio=1.8,
    )
    assert isinstance(res, DeterministicCheckResult)
    assert res.passed is True
    assert res.errors == []
    assert res.length_ratio <= 1.8


def test_check_translation_catches_missing_and_extra_placeholders() -> None:
    res = check_translation(
        "Hello {name}, you have {count} alerts.",
        "Hallo {user}, Sie haben Benachrichtigungen.",
    )
    assert res.passed is False
    assert res.missing_placeholders == ["{name}", "{count}"]
    assert res.extra_placeholders == ["{user}"]


def test_check_translation_catches_duplicate_placeholder_dropped() -> None:
    res = check_translation(
        "Hi {name}, confirm {name}.",
        "Hallo {name}, bestätigen Sie.",
    )
    assert res.passed is False
    assert res.missing_placeholders == ["{name}"]


def test_check_translation_catches_forbidden_and_missing_terms() -> None:
    res = check_translation(
        "Debug faster with TracePulse.",
        "Schneller debuggen mit SpurPuls.",
        glossary_hits={"TracePulse": "TracePulse"},
        forbidden_terms=["SpurPuls", "Trace-Puls"],
    )
    assert res.passed is False
    assert "TracePulse" in res.missing_required_terms
    assert "SpurPuls" in res.forbidden_term_hits


def test_check_translation_catches_empty_and_overlong() -> None:
    empty = check_translation("Hello", "   ")
    assert empty.passed is False
    assert empty.errors == ["Translation is empty."]

    overlong = check_translation("Deploy now", "X" * 40, max_length_ratio=2.0)
    assert overlong.passed is False
    assert overlong.exceeded_max_length is True


def test_eval_set_yaml_is_well_formed() -> None:
    eval_path = REPO_ROOT / "data" / "eval_set.yaml"
    data = yaml.safe_load(eval_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert 12 <= len(cases) <= 15

    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))

    supported = set(get_supported_languages())
    for case in cases:
        assert case["target_lang"] in supported
        assert case["source_text"].strip()
        # Every placeholder listed in must_preserve_placeholders actually exists in source_text.
        assert sorted(case["must_preserve_placeholders"]) == sorted(
            extract_placeholders(case["source_text"])
        )
        # Glossary lookup succeeds for every eval case.
        lookup_glossary(case["source_text"], case["target_lang"])


def test_review_result_schema_defaults() -> None:
    review = ReviewResult(passed=True)
    assert review.issues == []
    assert review.suggested_fix is None
