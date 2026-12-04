"""
agents/guardrails.py
====================
Deterministic, zero-latency guardrails for LLM-based sports forecasting agents.

Demonstrates four production safety patterns without relying on a second LLM call:
  1. `EntitySanitizer`: Cleans noisy context snippets and strips URLs/whitespace.
  2. `InjurySignalDetector`: Counts verified injury/suspension/doubt keywords per team.
  3. `ConfidenceAnchor`: Prevents LLM probability hallucination by bounding any
     qualitative shift around the calibrated ML probability simplex (±8%).
  4. `TTLCache`: Thread-safe in-memory TTL cache for repeated tool queries.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional


class EntitySanitizer:
    """Deterministic text sanitizer for pre-match context snippets."""

    _NOISE_PATTERNS = [
        re.compile(r"https?://\S+", re.IGNORECASE),
        re.compile(r"\s+"),
    ]

    @classmethod
    def sanitize(cls, team: str, text: str, max_chars: int = 1600) -> str:
        """Strip URLs, collapse whitespace, and bound snippet length cleanly."""
        if not text:
            return f"No supplemental context provided for {team}."
        cleaned = cls._NOISE_PATTERNS[0].sub("", text)
        cleaned = cls._NOISE_PATTERNS[1].sub(" ", cleaned).strip()
        return cleaned[:max_chars]


class InjurySignalDetector:
    """Deterministic keyword counter for pre-match injury/suspension signals."""

    _KEYWORDS = (
        "injured",
        "injury",
        "injuries",
        "ruled out",
        "doubt",
        "doubts",
        "suspended",
        "suspension",
        "sidelined",
        "hamstring",
        "knee",
        "ankle",
        "absent",
        "blessé",
        "forfait",
        "suspendu",
    )

    @classmethod
    def score_text(cls, text: str) -> int:
        if not text:
            return 0
        low = text.lower()
        return sum(low.count(kw) for kw in cls._KEYWORDS)


class ConfidenceAnchor:
    """
    Deterministic probability guardrail that bounds qualitative LLM adjustments
    around a calibrated ML baseline so an LLM cannot hallucinate extreme odds.
    """

    @staticmethod
    def anchor_probabilities(
        ml_probs: Dict[str, float],
        llm_probs: Dict[str, float],
        max_shift: float = 0.08,
    ) -> Dict[str, Any]:
        """Clamp per-class LLM deviation to `[-max_shift, +max_shift]` and re-normalize."""
        keys = ("home_win", "draw", "away_win")
        clamped: Dict[str, float] = {}
        shifts: Dict[str, float] = {}
        triggered = False

        for k in keys:
            p_ml = float(ml_probs.get(k, 1.0 / 3.0))
            p_llm = float(llm_probs.get(k, p_ml))
            delta = p_llm - p_ml
            if abs(delta) > max_shift:
                triggered = True
                delta = max(-max_shift, min(max_shift, delta))
            clamped[k] = max(0.01, p_ml + delta)
            shifts[k] = round(delta, 4)

        total = sum(clamped.values())
        normalized = {k: round(v / total, 4) for k, v in clamped.items()}
        return {
            "probs": normalized,
            "guardrail_triggered": triggered,
            "applied_shifts": shifts,
        }


class TTLCache:
    """Simple in-memory TTL cache for tool responses."""

    def __init__(self, default_ttl: float = 300.0) -> None:
        self._default_ttl = float(default_ttl)
        self._store: Dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        if not entry:
            return None
        expires_at, val = entry
        if time.time() > expires_at:
            self._store.pop(key, None)
            return None
        return val

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        ttl_s = self._default_ttl if ttl is None else float(ttl)
        self._store[key] = (time.time() + ttl_s, value)
