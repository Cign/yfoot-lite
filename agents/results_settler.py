"""
agents/results_settler.py
=========================
Automated Results-Settlement Agent for YFoot Lite.

Confronts open predictions in the isolated DuckDB Eval Ledger against real
match outcomes:
  - Historical blind-backtest fixtures: settled directly from `fact_match` in
    `yfoot_lite.duckdb`.
  - Live fixtures: optionally settles completed matches via football-data.org
    API (when `FOOTBALL_DATA_API_KEY` is set) or CLI arguments.

Computes proper scoring rules (RPS, Brier Score, Log-Loss, Hit) and prints the
updated Head-to-Head Leaderboard (Harness LLM Agent vs ML Models vs Market).

Usage:
    python -m agents.results_settler
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from fastmcp import Client

from agents.demo_agent import _extract_json_content
from mcp_server import server as yfoot_srv


def _fetch_live_pl_results() -> list[dict[str, Any]]:
    """Optional live Premier League result fetcher via football-data.org v4."""
    api_key = os.getenv("FOOTBALL_DATA_API_KEY", "").strip()
    if not api_key:
        return []
    try:
        import httpx

        resp = httpx.get(
            "https://api.football-data.org/v4/competitions/PL/matches",
            params={"status": "FINISHED"},
            headers={"X-Auth-Token": api_key},
            timeout=10.0,
        )
        if resp.status_code != 200:
            return []
        results = []
        for m in resp.json().get("matches", []):
            ft = m.get("score", {}).get("fullTime", {})
            if ft.get("home") is None or ft.get("away") is None:
                continue
            dt_s = str(m.get("utcDate", ""))[:10]
            h = m.get("homeTeam", {}).get("shortName") or m.get("homeTeam", {}).get("name", "")
            a = m.get("awayTeam", {}).get("shortName") or m.get("awayTeam", {}).get("name", "")
            results.append(
                {
                    "match_id": f"live:{dt_s}:{h}:{a}",
                    "home_score": int(ft["home"]),
                    "away_score": int(ft["away"]),
                }
            )
        return results
    except Exception:
        return []


async def settle_and_report() -> dict[str, Any]:
    live_results = _fetch_live_pl_results()
    async with Client(yfoot_srv.mcp) as client:
        settle_res = _extract_json_content(
            await client.call_tool(
                "yfoot_settle_predictions",
                {"manual_results": live_results} if live_results else {},
            )
        )
        board = _extract_json_content(await client.call_tool("yfoot_leaderboard", {}))
    return {"settlement": settle_res, "leaderboard": board}


def main() -> None:
    out = asyncio.run(settle_and_report())
    s = out["settlement"]
    b = out["leaderboard"]
    print(
        f"[Results Settler] Settled now: {s['settled_now']} | "
        f"Total settled: {s['total_settled']} | Open: {s['total_open']}"
    )
    print("\n=== YFoot Lite Head-to-Head Arena Leaderboard (Ranked by Mean RPS ↓) ===")
    if not b["standings"]:
        print("No settled predictions yet.")
        return
    header = f"{'Rank':<5} {'Predictor':<28} {'N':>4} {'RPS ↓':>9} {'LogLoss ↓':>10} {'Brier ↓':>9} {'Acc ↑':>8}"
    print(header)
    print("-" * len(header))
    for row in b["standings"]:
        print(
            f"{row['rank']:<5} {row['predictor']:<28} {row['matches']:>4} "
            f"{row['mean_rps']:>9.5f} {row['mean_log_loss']:>10.5f} "
            f"{row['mean_brier']:>9.5f} {row['accuracy_pct']:>7.2f}%"
        )


if __name__ == "__main__":
    main()
