"""Tests for deterministic agent guardrails."""

from agents.guardrails import ConfidenceAnchor, EntitySanitizer, TTLCache


def test_entity_sanitizer_strips_urls_and_whitespace() -> None:
    cleaned = EntitySanitizer.sanitize("Arsenal", "Check https://example.com   Saka   is fit.")
    assert "https://" not in cleaned
    assert "Saka is fit." in cleaned


def test_confidence_anchor_clamps_hallucinated_shift() -> None:
    res = ConfidenceAnchor.anchor_probabilities(
        ml_probs={"home_win": 0.50, "draw": 0.25, "away_win": 0.25},
        llm_probs={"home_win": 0.90, "draw": 0.05, "away_win": 0.05},
        max_shift=0.08,
    )
    assert res["guardrail_triggered"] is True
    assert abs(sum(res["probs"].values()) - 1.0) < 1e-3
    assert res["probs"]["home_win"] < 0.65


def test_ttl_cache_roundtrip() -> None:
    cache = TTLCache(default_ttl=60.0)
    cache.set("k", {"elo": 1800})
    assert cache.get("k") == {"elo": 1800}
    assert cache.get("missing") is None
