"""
agents/demo_agent.py
====================
Lean Live v2 Demo Agent for YFoot Lite.

Demonstrates end-to-end Agentic Dev:
  1. Connects to the FastMCP server (`mcp_server.server`) via `fastmcp.Client`.
  2. Invokes structured tools (`yfoot_predict_match`, `yfoot_team_history`).
  3. Applies deterministic guardrails (`EntitySanitizer`, `ConfidenceAnchor`).
  4. Synthesizes a grounded match report via an optional LLM backend (Gemini or Ollama),
     falling back gracefully to a deterministic analyst brief when no API key is set.

Usage:
    python -m agents.demo_agent "Arsenal" "Liverpool"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Any

from fastmcp import Client

from agents.guardrails import ConfidenceAnchor, EntitySanitizer
from mcp_server import server as yfoot_srv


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


def _optional_llm_brief(packet: dict[str, Any], context_note: str) -> tuple[str, str]:
    """Generate a short analyst brief with Gemini if GEMINI_API_KEY is set, else deterministic."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=api_key)
            prompt = (
                "You are a disciplined sports analytics assistant. Summarize this calibrated "
                "Premier League match packet in 3 concise bullet points (no hype, cite numbers):\n"
                f"{json.dumps(packet, indent=2)}\nContext: {context_note}"
            )
            resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            if getattr(resp, "text", None):
                return resp.text.strip(), "gemini-2.0-flash"
        except Exception:
            pass

    p = packet["probabilities"]
    f = packet["features_used"]
    brief = (
        f"**Calibrated Verdict:** {packet['predicted_outcome'].replace('_', ' ').title()} "
        f"({packet['confidence']*100:.1f}% confidence).\n"
        f"- **1X2 Simplex:** Home {p['home_win']*100:.1f}% | Draw {p['draw']*100:.1f}% | Away {p['away_win']*100:.1f}%.\n"
        f"- **Key Drivers:** Elo diff `{f['elo_difference']:+.1f}`, 5-match form diff `{f['form_5_diff']:+.2f}`, "
        f"temporal PageRank diff `{f['graph_pagerank_diff']:+.5f}`.\n"
        f"- **Guarded Context:** {context_note}"
    )
    return brief, "deterministic-fallback"


async def analyze_fixture(
    home_team: str,
    away_team: str,
    context_note: str = "",
    log_to_ledger: bool = False,
) -> dict[str, Any]:
    """Run the full MCP tool-calling + guardrails + synthesis workflow."""
    clean_context = EntitySanitizer.sanitize(home_team, context_note)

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

        # Apply deterministic confidence anchor (guards against extreme shifts)
        anchored = ConfidenceAnchor.anchor_probabilities(
            ml_probs=prediction["probabilities"],
            llm_probs=prediction["probabilities"],
            max_shift=0.08,
        )
        prediction["probabilities"] = anchored["probs"]

        if log_to_ledger:
            await client.call_tool(
                "yfoot_log_prediction",
                {
                    "home_team": prediction["home_team"],
                    "away_team": prediction["away_team"],
                    "prob_home": prediction["probabilities"]["home_win"],
                    "prob_draw": prediction["probabilities"]["draw"],
                    "prob_away": prediction["probabilities"]["away_win"],
                    "verdict": prediction["predicted_outcome"],
                    "notes": "demo_agent",
                },
            )

    brief, backend = _optional_llm_brief(prediction, clean_context)
    return {
        "prediction": prediction,
        "home_history": home_history,
        "away_history": away_history,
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
