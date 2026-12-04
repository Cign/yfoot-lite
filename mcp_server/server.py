"""
mcp_server/server.py
====================
Lean FastMCP 3.x server for YFoot Lite (Live Agent v2).

Supports:
  - stdio transport (default, for Claude Desktop / Cursor / Antigravity / MCP clients)
  - Streamable HTTP transport (`python -m mcp_server.server --http --port 8765`)

Exposes:
  - Tools (5):
      1. `yfoot_list_teams`      — List canonical Premier League teams in the warehouse
      2. `yfoot_team_history`    — Query recent match history & summary stats for a team
      3. `yfoot_predict_match`   — Calibrated 1X2 prediction (Base-5 + Conservative Graph-2)
      4. `yfoot_log_prediction`  — Append a prediction to the isolated DuckDB Eval Ledger
      5. `yfoot_eval_summary`    — Retrieve logged predictions & ledger summary
  - Resource (1): `yfoot://features/schema`
  - Prompt   (1): `yfoot_match_verdict`
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import joblib
import numpy as np
import pandas as pd
from fastmcp import FastMCP

from agents.guardrails import TTLCache
from ml.modeling_v2 import ALL_FEATURES, BASE_FEATURES, GRAPH_FEATURES, apply_temperature

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("YFOOT_DB_PATH", str(ROOT_DIR / "yfoot_lite.duckdb")))
LEDGER_PATH = Path(os.getenv("YFOOT_LEDGER_PATH", str(ROOT_DIR / "yfoot_eval_ledger.duckdb")))
BUNDLE_PATH = Path(
    os.getenv("YFOOT_MODELS_DIR", str(ROOT_DIR / "models_v2"))
) / "yfoot_lite_bundle.joblib"

mcp = FastMCP("yfoot-lite")
_CACHE = TTLCache(default_ttl=120.0)
_BUNDLE_CACHE: dict[str, Any] = {}


def _connect_warehouse() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"DuckDB warehouse not found at {DB_PATH}. Run `python -m etl.pipeline` first."
        )
    return duckdb.connect(str(DB_PATH), read_only=True)


def _load_bundle() -> dict[str, Any]:
    if "bundle" not in _BUNDLE_CACHE:
        if not BUNDLE_PATH.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {BUNDLE_PATH}. Run `python -m ml.modeling_v2` first."
            )
        _BUNDLE_CACHE["bundle"] = joblib.load(BUNDLE_PATH)
    return _BUNDLE_CACHE["bundle"]


def _resolve_team(con: duckdb.DuckDBPyConnection, query: str) -> str:
    teams = [r[0] for r in con.execute("SELECT team_name FROM dim_team ORDER BY team_name").fetchall()]
    q = query.strip().lower()
    for t in teams:
        if t.lower() == q:
            return t
    for t in teams:
        if q in t.lower():
            return t
    raise ValueError(f"Unknown team '{query}'. Call `yfoot_list_teams` for valid names.")


def _latest_team_snapshot(con: duckdb.DuckDBPyConnection, team_name: str) -> dict[str, float]:
    row = con.execute(
        """
        SELECT
            home_name, away_name, home_elo, away_elo,
            form_3_diff, form_5_diff,
            graph_pagerank_home, graph_pagerank_away, graph_strength_diff
        FROM mart_match_features
        WHERE home_name = ? OR away_name = ?
        ORDER BY date_dt DESC, match_id DESC
        LIMIT 1
        """,
        [team_name, team_name],
    ).fetchone()
    if not row:
        return {"elo": 1500.0, "pagerank": 0.04}
    is_home = row[0] == team_name
    return {
        "elo": float(row[2] if is_home else row[3]),
        "pagerank": float(row[6] if is_home else row[7]),
    }


def _recent_form_points(con: duckdb.DuckDBPyConnection, team_name: str, n: int) -> float:
    rows = con.execute(
        """
        SELECT home_name, home_score, away_score
        FROM mart_match_features
        WHERE home_name = ? OR away_name = ?
        ORDER BY date_dt DESC, match_id DESC
        LIMIT ?
        """,
        [team_name, team_name, n],
    ).fetchall()
    pts = 0.0
    for h_name, hs, as_ in rows:
        if hs == as_:
            pts += 1.0
        elif (h_name == team_name and hs > as_) or (h_name != team_name and as_ > hs):
            pts += 3.0
    return pts / max(len(rows), 1)


@mcp.tool()
def yfoot_list_teams() -> dict[str, Any]:
    """List all canonical Premier League teams available in the YFoot Lite warehouse."""
    cached = _CACHE.get("teams")
    if cached is not None:
        return cached
    con = _connect_warehouse()
    try:
        teams = [r[0] for r in con.execute("SELECT team_name FROM dim_team ORDER BY team_name").fetchall()]
        n_matches = int(con.execute("SELECT COUNT(*) FROM mart_match_features").fetchone()[0])
    finally:
        con.close()
    res = {"teams": teams, "count": len(teams), "warehouse_matches": n_matches}
    _CACHE.set("teams", res)
    return res


@mcp.tool()
def yfoot_team_history(team: str, last_n: int = 5) -> dict[str, Any]:
    """Return the last N Premier League matches and summary form metrics for a team."""
    con = _connect_warehouse()
    try:
        canonical = _resolve_team(con, team)
        rows = con.execute(
            """
            SELECT CAST(date_dt AS VARCHAR), home_name, away_name, home_score, away_score, home_elo, away_elo
            FROM mart_match_features
            WHERE home_name = ? OR away_name = ?
            ORDER BY date_dt DESC, match_id DESC
            LIMIT ?
            """,
            [canonical, canonical, max(1, min(int(last_n), 20))],
        ).fetchall()
        snap = _latest_team_snapshot(con, canonical)
    finally:
        con.close()

    matches = []
    wins = draws = losses = 0
    for dt_s, h, a, hs, as_, he, ae in rows:
        is_home = h == canonical
        gf, ga = (hs, as_) if is_home else (as_, hs)
        outcome = "W" if gf > ga else ("D" if gf == ga else "L")
        wins += outcome == "W"
        draws += outcome == "D"
        losses += outcome == "L"
        matches.append(
            {
                "date": str(dt_s)[:10],
                "home": h,
                "away": a,
                "score": f"{int(hs)}-{int(as_)}",
                "outcome": outcome,
            }
        )

    return {
        "team": canonical,
        "latest_elo": round(snap["elo"], 1),
        "latest_pagerank": round(snap["pagerank"], 5),
        "record": {"wins": wins, "draws": draws, "losses": losses},
        "recent_matches": matches,
    }


@mcp.tool()
def yfoot_predict_match(
    home_team: str,
    away_team: str,
    feature_overrides: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """
    Predict calibrated 1X2 match probabilities using the YFoot Lite Graph-7 Ensemble.
    Optionally accepts `feature_overrides` for counterfactual What-If analysis.
    """
    con = _connect_warehouse()
    try:
        h_name = _resolve_team(con, home_team)
        a_name = _resolve_team(con, away_team)
        h_snap = _latest_team_snapshot(con, h_name)
        a_snap = _latest_team_snapshot(con, a_name)
        f3_diff = _recent_form_points(con, h_name, 3) - _recent_form_points(con, a_name, 3)
        f5_diff = _recent_form_points(con, h_name, 5) - _recent_form_points(con, a_name, 5)
    finally:
        con.close()

    elo_diff = h_snap["elo"] - a_snap["elo"]
    # Elo-derived neutral prior when live market odds are not injected
    p_home_prior = 1.0 / (1.0 + 10.0 ** (-(elo_diff + 55.0) / 400.0))
    p_draw_prior = 0.25 * (1.0 - abs(2.0 * p_home_prior - 1.0) * 0.5)
    p_away_prior = max(0.05, 1.0 - p_home_prior - p_draw_prior)
    norm = p_home_prior + p_draw_prior + p_away_prior

    features: dict[str, float] = {
        "elo_difference": round(elo_diff, 2),
        "form_3_diff": round(f3_diff, 3),
        "form_5_diff": round(f5_diff, 3),
        "implied_prob_home": round(p_home_prior / norm, 4),
        "implied_prob_away": round(p_away_prior / norm, 4),
        "graph_pagerank_diff": round(h_snap["pagerank"] - a_snap["pagerank"], 5),
        "graph_strength_diff": round((h_snap["pagerank"] - a_snap["pagerank"]) * 120.0, 3),
    }
    if feature_overrides:
        for k, v in feature_overrides.items():
            if k in features:
                features[k] = float(v)

    bundle = _load_bundle()
    X = pd.DataFrame([{c: features.get(c, bundle["medians"].get(c, 0.0)) for c in bundle["features"]}])
    p_lgb = apply_temperature(bundle["lgbm"].predict_proba(X), bundle["temperature_lgbm"])
    p_lr = bundle["logreg"].predict_proba(X)
    w = float(bundle["blend_weight_lgbm"])
    p_ens = apply_temperature(w * p_lgb + (1.0 - w) * p_lr, bundle["temperature_ensemble"])[0]

    # Class order: 0=Home Win, 1=Away Win, 2=Draw
    probs = {
        "home_win": round(float(p_ens[0]), 4),
        "draw": round(float(p_ens[2]), 4),
        "away_win": round(float(p_ens[1]), 4),
    }
    verdict = max(probs, key=probs.get)
    return {
        "match": f"{h_name} vs {a_name}",
        "home_team": h_name,
        "away_team": a_name,
        "probabilities": probs,
        "predicted_outcome": verdict,
        "confidence": probs[verdict],
        "features_used": features,
        "model": "YFoot-Lite Graph-7 Calibrated Ensemble",
    }


def _init_ledger(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS eval_ledger (
            logged_at_utc VARCHAR,
            home_team VARCHAR,
            away_team VARCHAR,
            prob_home DOUBLE,
            prob_draw DOUBLE,
            prob_away DOUBLE,
            verdict VARCHAR,
            notes VARCHAR
        )
        """
    )


@mcp.tool()
def yfoot_log_prediction(
    home_team: str,
    away_team: str,
    prob_home: float,
    prob_draw: float,
    prob_away: float,
    verdict: str,
    notes: str = "",
) -> dict[str, Any]:
    """Persist a match forecast to the isolated DuckDB evaluation ledger."""
    con = duckdb.connect(str(LEDGER_PATH))
    try:
        _init_ledger(con)
        ts = datetime.now(timezone.utc).isoformat()
        con.execute(
            "INSERT INTO eval_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [ts, home_team, away_team, prob_home, prob_draw, prob_away, verdict, notes],
        )
        total = int(con.execute("SELECT COUNT(*) FROM eval_ledger").fetchone()[0])
    finally:
        con.close()
    return {"status": "logged", "logged_at_utc": ts, "total_entries": total}


@mcp.tool()
def yfoot_eval_summary(limit: int = 20) -> dict[str, Any]:
    """Return recent predictions stored in the isolated DuckDB evaluation ledger."""
    if not LEDGER_PATH.exists():
        return {"total_entries": 0, "recent": []}
    con = duckdb.connect(str(LEDGER_PATH), read_only=True)
    try:
        _init_ledger(con)
        total = int(con.execute("SELECT COUNT(*) FROM eval_ledger").fetchone()[0])
        rows = con.execute(
            "SELECT * FROM eval_ledger ORDER BY logged_at_utc DESC LIMIT ?",
            [max(1, min(int(limit), 100))],
        ).fetchall()
    finally:
        con.close()
    cols = ["logged_at_utc", "home_team", "away_team", "prob_home", "prob_draw", "prob_away", "verdict", "notes"]
    return {"total_entries": total, "recent": [dict(zip(cols, r)) for r in rows]}


@mcp.resource("yfoot://features/schema")
def feature_schema_resource() -> str:
    """Expose the YFoot Lite Gold Feature Store schema as a structured MCP resource."""
    return json.dumps(
        {
            "warehouse": "DuckDB (Star Schema + Gold Feature Store)",
            "base_features": BASE_FEATURES,
            "conservative_graph_features": GRAPH_FEATURES,
            "all_features": ALL_FEATURES,
            "anti_leakage": "Rolling 365-day NetworkX graph strictly built on date < match_date",
        },
        indent=2,
    )


@mcp.prompt()
def yfoot_match_verdict(home_team: str, away_team: str) -> str:
    """Reusable MCP prompt template for grounded, calibrated football match analysis."""
    return (
        f"Analyze the Premier League fixture {home_team} (Home) vs {away_team} (Away).\n"
        "1. Call `yfoot_predict_match` to obtain calibrated 1X2 probabilities and features.\n"
        "2. Call `yfoot_team_history` for both teams to inspect recent form.\n"
        "3. Provide a concise, grounded tactical summary without deviating by more than ±8% "
        "from the calibrated model probabilities."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="YFoot Lite FastMCP 3.x Server")
    parser.add_argument("--http", action="store_true", help="Run Streamable HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
