"""
agents/demo_agent.py
====================
Lean Live v2 Demo Agent for YFoot Lite.

Demonstrates end-to-end Agentic Dev:
  1. Connects to the FastMCP server (`mcp_server.server`) via `fastmcp.Client`.
  2. Invokes structured tools (`yfoot_predict_match`, `yfoot_team_history`, `yfoot_fetch_live_intel`).
  3. Applies deterministic guardrails (`EntitySanitizer`, `InjurySignalDetector`, `ConfidenceAnchor`).
  4. Synthesizes a grounded match report via Gemini REST API (when `GEMINI_API_KEY` is set)
     or a deterministic Bayesian live-intel synthesizer (zero-key local fallback).

Usage:
    python -m agents.demo_agent "Arsenal" "Liverpool"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastmcp import Client

from agents.guardrails import ConfidenceAnchor, EntitySanitizer, InjurySignalDetector
from mcp_server import server as yfoot_srv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)


def _extract_json_content(result: Any) -> dict[str, Any]:
    """Normalize FastMCP CallToolResult payloads across FastMCP 2.x/3.x."""
    if hasattr(result, "data") and isinstance(result.data, dict):
        return result.data
    if hasattr(result, "content") and result.content:
        text = getattr(result.content[0], "text", "")
        if text:
            return json.loads(text)
    if isinstance(result, dict):
        return result
    raise ValueError(f"Unexpected MCP tool response: {type(result)}")


def _deterministic_live_adjustment(
    ml_probs: dict[str, float],
    live_intel: dict[str, Any],
    context_note: str,
) -> tuple[dict[str, float], list[str]]:
    """
    Compute a bounded qualitative 1X2 proposal from live Premier League standings
    and injury/absence signals before applying `ConfidenceAnchor (±8%)`.
    """
    reasons: list[str] = []
    shift_home = 0.0
    shift_away = 0.0
    shift_draw = 0.0

    stds = live_intel.get("live_standings") or {}
    h_std = stds.get("home")
    a_std = stds.get("away")
    if h_std and a_std and h_std.get("played", 0) > 0 and a_std.get("played", 0) > 0:
        h_ppg = h_std["points"] / max(h_std["played"], 1)
        a_ppg = a_std["points"] / max(a_std["played"], 1)
        ppg_gap = h_ppg - a_ppg
        # Small live-form nudge (±0.04 max) from current season PPG differential
        nudge = max(-0.04, min(0.04, ppg_gap * 0.03))
        shift_home += nudge
        shift_away -= nudge
        reasons.append(
            f"Live table edge: {h_std['team']} (#{h_std['rank']}, {h_ppg:.2f} PPG) vs "
            f"{a_std['team']} (#{a_std['rank']}, {a_ppg:.2f} PPG) -> {nudge:+.3f} home nudge"
        )

    combined_text = f"{context_note} {live_intel.get('sanitized_intel', '')}"
    inj_count = InjurySignalDetector.score_text(combined_text)
    if inj_count >= 2:
        # Elevated squad uncertainty slightly increases draw weight & softens heavy favorite
        shift_draw += 0.025
        if ml_probs["home_win"] >= ml_probs["away_win"]:
            shift_home -= 0.025
        else:
            shift_away -= 0.025
        reasons.append(f"Squad uncertainty ({inj_count} injury/doubt signals) -> +2.5% Draw caution")

    proposed = {
        "home_win": max(0.02, ml_probs["home_win"] + shift_home),
        "draw": max(0.05, ml_probs["draw"] + shift_draw),
        "away_win": max(0.02, ml_probs["away_win"] + shift_away),
    }
    s = sum(proposed.values())
    return {k: round(v / s, 4) for k, v in proposed.items()}, reasons


def _gemini_rest_synthesis(
    packet: dict[str, Any],
    live_intel: dict[str, Any],
    context_note: str,
) -> tuple[dict[str, float] | None, str | None, str | None]:
    """Optional Gemini synthesis via stdlib REST (zero extra package dependencies)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, None, None

    prompt = (
        "You are a disciplined sports analytics agent. Given this calibrated ML match packet "
        "and live sanitized pre-match intel, return ONLY valid JSON with keys:\n"
        '{"home_win": float, "draw": float, "away_win": float, "brief": "3 concise bullet points citing numbers and live intel"}\n'
        f"Match Packet:\n{json.dumps(packet, indent=2)}\n"
        f"Live Standings & News:\n{live_intel.get('sanitized_intel', '')}\n"
        f"User Context: {context_note}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
    ).encode("utf-8")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    try:
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            payload = json.loads(resp.read())
        txt = payload["candidates"][0]["content"]["parts"][0]["text"]
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            p = {
                "home_win": float(parsed["home_win"]),
                "draw": float(parsed["draw"]),
                "away_win": float(parsed["away_win"]),
            }
            tot = sum(p.values())
            if tot > 0:
                p = {k: round(v / tot, 4) for k, v in p.items()}
                return p, str(parsed.get("brief", "")).strip(), "gemini-2.0-flash"
    except Exception:
        pass
    return None, None, None


def _build_analyst_brief(
    prediction: dict[str, Any],
    agent_probs: dict[str, float],
    live_intel: dict[str, Any],
    reasons: list[str],
    context_note: str,
) -> str:
    f = prediction["features_used"]
    verdict = max(agent_probs, key=agent_probs.get)
    conf = agent_probs[verdict]

    headlines = live_intel.get("headlines") or []
    hl_str = (
        "; ".join(f"{h['title']} ({h.get('published', '')})" for h in headlines[:2])
        if headlines
        else "No fresh match headlines returned."
    )
    reason_str = " | ".join(reasons) if reasons else "Aligned directly with calibrated ML prior."

    return (
        f"**AI Agent Verdict:** {verdict.replace('_', ' ').title()} "
        f"(`{conf*100:.1f}%` confidence)\n"
        f"- **Agent 1X2 Simplex:** Home `{agent_probs['home_win']*100:.1f}%` · "
        f"Draw `{agent_probs['draw']*100:.1f}%` · Away `{agent_probs['away_win']*100:.1f}%`\n"
        f"- **Quantitative Drivers:** Elo diff `{f['elo_difference']:+.1f}` · "
        f"5-match form diff `{f['form_5_diff']:+.2f}` · "
        f"temporal PageRank diff `{f['graph_pagerank_diff']:+.5f}`\n"
        f"- **Live Intel & Guardrails (`{live_intel.get('source', 'offline')}`):** {reason_str}\n"
        f"- **Latest Headlines:** {hl_str}"
        + (f"\n- **Custom Note:** {context_note}" if context_note else "")
    )


async def analyze_fixture(
    home_team: str,
    away_team: str,
    context_note: str = "",
    log_to_ledger: bool = False,
    fetch_live: bool = True,
) -> dict[str, Any]:
    """Run the full MCP tool-calling + live intel + guardrails + synthesis workflow."""
    clean_context = EntitySanitizer.sanitize(home_team, context_note) if context_note else ""

    async with Client(yfoot_srv.mcp) as client:
        pred_raw = await client.call_tool(
            "yfoot_predict_match", {"home_team": home_team, "away_team": away_team}
        )
        home_hist_raw = await client.call_tool(
            "yfoot_team_history", {"team": home_team, "last_n": 5}
        )
        away_hist_raw = await client.call_tool(
            "yfoot_team_history", {"team": away_team, "last_n": 5}
        )

        prediction = _extract_json_content(pred_raw)
        home_history = _extract_json_content(home_hist_raw)
        away_history = _extract_json_content(away_hist_raw)

        if fetch_live:
            live_raw = await client.call_tool(
                "yfoot_fetch_live_intel",
                {"home_team": prediction["home_team"], "away_team": prediction["away_team"]},
            )
            live_intel = _extract_json_content(live_raw)
        else:
            live_intel = {
                "source": "skipped",
                "snippet_count": 0,
                "headlines": [],
                "live_standings": {},
                "injury_signal_count": 0,
                "sanitized_intel": clean_context or "Live intel disabled.",
            }

        ml_anchor = prediction["probabilities"]
        gem_probs, gem_brief, gem_backend = _gemini_rest_synthesis(
            prediction, live_intel, clean_context
        )

        if gem_probs is not None:
            proposed_probs = gem_probs
            backend = gem_backend or "gemini-2.0-flash"
            reasons = ["Gemini LLM synthesis anchored on ML & live intel."]
        else:
            proposed_probs, reasons = _deterministic_live_adjustment(
                ml_anchor, live_intel, clean_context
            )
            backend = f"live-bayesian-agent ({live_intel.get('source', 'offline')})"

        anchored = ConfidenceAnchor.anchor_probabilities(
            ml_probs=ml_anchor,
            llm_probs=proposed_probs,
            max_shift=0.08,
        )
        agent_probs = anchored["probs"]
        agent_verdict = max(agent_probs, key=agent_probs.get)

        if gem_brief:
            brief = gem_brief
        else:
            brief = _build_analyst_brief(
                prediction, agent_probs, live_intel, reasons, clean_context
            )

        all_models = dict(prediction.get("all_models") or {})
        all_models["ai_agent_guarded"] = {
            "probabilities": agent_probs,
            "predicted_outcome": agent_verdict,
            "confidence": agent_probs[agent_verdict],
        }
        prediction["all_models"] = all_models
        prediction["probabilities"] = agent_probs
        prediction["predicted_outcome"] = agent_verdict
        prediction["confidence"] = agent_probs[agent_verdict]

        if log_to_ledger:
            for model_key, m_res in all_models.items():
                mp = m_res["probabilities"]
                await client.call_tool(
                    "yfoot_log_prediction",
                    {
                        "home_team": prediction["home_team"],
                        "away_team": prediction["away_team"],
                        "predictor": model_key,
                        "mode": "live",
                        "prob_home": mp["home_win"],
                        "prob_draw": mp["draw"],
                        "prob_away": mp["away_win"],
                        "verdict": m_res["predicted_outcome"],
                        "notes": f"Live UI/CLI comparison ({live_intel.get('source', 'local')})",
                    },
                )

    return {
        "prediction": prediction,
        "all_models": all_models,
        "home_history": home_history,
        "away_history": away_history,
        "live_intel": live_intel,
        "guardrails": anchored,
        "synthesis_backend": backend,
        "analyst_brief": brief,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="YFoot Lite Live v2 Demo Agent")
    parser.add_argument("home_team", help="Home team name (e.g., Arsenal)")
    parser.add_argument("away_team", help="Away team name (e.g., Liverpool)")
    parser.add_argument("--context", default="", help="Optional pre-match context snippet")
    parser.add_argument("--log", action="store_true", help="Log forecast to DuckDB eval ledger")
    args = parser.parse_args()

    result = asyncio.run(
        analyze_fixture(args.home_team, args.away_team, args.context, log_to_ledger=args.log)
    )
    print(result["analyst_brief"])
    print(f"\n[Backend: {result['synthesis_backend']} | Guardrail triggered: {result['guardrails']['guardrail_triggered']}]")


if __name__ == "__main__":
    main()
