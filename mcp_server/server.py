"""
mcp_server/server.py
====================
FastMCP 3.x server for YFoot Lite (Live Agent v2 & SOTA Arena).

Supports:
  - stdio transport (default, for Antigravity / Claude Desktop / Cursor / MCP clients)
  - Streamable HTTP transport (`python -m mcp_server.server --http --port 8765`)

Exposes:
  - Tools (9):
      1. `yfoot_list_teams`          — List canonical Premier League teams in the warehouse
      2. `yfoot_team_history`        — Query recent match history & summary stats for a team
      3. `yfoot_predict_match`       — Calibrated 1X2 prediction (Base-5 + Conservative Graph-2)
      4. `yfoot_get_blind_fixtures`  — Strict pre-match blind fixtures (no scores/outcomes)
      5. `yfoot_predict_match_models`— All ML baselines + devigged Bookmaker Market on a fixture
      6. `yfoot_fetch_live_intel`    — Guarded live web/news pre-match intel fetcher
      7. `yfoot_log_prediction`      — Persist a predictor's forecast to the isolated Eval Ledger
      8. `yfoot_settle_predictions`  — Confront open predictions with real results & compute RPS/Brier/LogLoss
      9. `yfoot_leaderboard`         — Head-to-head Arena Leaderboard (LLM Agent vs ML vs Market)
     10. `yfoot_eval_summary`        — Retrieve recent logged predictions & ledger summary
  - Resource (1): `yfoot://features/schema`
  - Prompts  (2): `yfoot_match_verdict`, `yfoot_sota_blind_arena`
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import joblib
import numpy as np
import pandas as pd
from fastmcp import FastMCP

from agents.guardrails import EntitySanitizer, TTLCache
from ml.modeling_v2 import (
    ALL_FEATURES,
    BASE_FEATURES,
    GRAPH_FEATURES,
    apply_temperature,
    power_devig,
    rps_per_match,
)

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


def _recent_form_points(
    con: duckdb.DuckDBPyConnection,
    team_name: str,
    n: int,
    before_date: Optional[str] = None,
) -> float:
    if before_date:
        rows = con.execute(
            """
            SELECT home_name, home_score, away_score
            FROM mart_match_features
            WHERE (home_name = ? OR away_name = ?) AND CAST(date_dt AS DATE) < CAST(? AS DATE)
            ORDER BY date_dt DESC, match_id DESC
            LIMIT ?
            """,
            [team_name, team_name, before_date, n],
        ).fetchall()
    else:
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


def _recent_matches_before(
    con: duckdb.DuckDBPyConnection, team_name: str, before_date: str, limit: int = 5
) -> list[dict[str, Any]]:
    rows = con.execute(
        """
        SELECT CAST(date_dt AS VARCHAR), home_name, away_name, home_score, away_score
        FROM mart_match_features
        WHERE (home_name = ? OR away_name = ?) AND CAST(date_dt AS DATE) < CAST(? AS DATE)
        ORDER BY date_dt DESC, match_id DESC
        LIMIT ?
        """,
        [team_name, team_name, before_date, limit],
    ).fetchall()
    out = []
    for dt_s, h, a, hs, as_ in rows:
        is_home = h == team_name
        gf, ga = (int(hs), int(as_)) if is_home else (int(as_), int(hs))
        res = "W" if gf > ga else ("D" if gf == ga else "L")
        out.append(
            {
                "date": str(dt_s)[:10],
                "opponent": a if is_home else h,
                "venue": "H" if is_home else "A",
                "score": f"{gf}-{ga}",
                "result": res,
            }
        )
    return out


def _score_models_on_features(
    features: dict[str, float], strict_oos: bool = False
) -> dict[str, dict[str, Any]]:
    """Run all trained ML models + devigged market baseline on a single feature dict."""
    bundle = _load_bundle()
    X = pd.DataFrame([{c: features.get(c, bundle["medians"].get(c, 0.0)) for c in bundle["features"]}])

    lgb_model = bundle["lgbm_oos"] if (strict_oos and "lgbm_oos" in bundle) else bundle["lgbm"]
    lr_model = bundle["logreg_oos"] if (strict_oos and "logreg_oos" in bundle) else bundle["logreg"]

    p_lgb = apply_temperature(lgb_model.predict_proba(X), bundle["temperature_lgbm"])[0]
    p_lr = lr_model.predict_proba(X)[0]
    w = float(bundle["blend_weight_lgbm"])
    p_ens = apply_temperature(
        (w * p_lgb + (1.0 - w) * p_lr).reshape(1, -1), bundle["temperature_ensemble"]
    )[0]

    def _fmt(vec: np.ndarray) -> dict[str, Any]:
        # Class order: 0=Home Win, 1=Away Win, 2=Draw
        probs = {
            "home_win": round(float(vec[0]), 4),
            "draw": round(float(vec[2]), 4),
            "away_win": round(float(vec[1]), 4),
        }
        verdict = max(probs, key=probs.get)
        return {"probabilities": probs, "predicted_outcome": verdict, "confidence": probs[verdict]}

    # Devigged Bookmaker Market reference
    imp_h = float(features.get("implied_prob_home", 0.42))
    imp_a = float(features.get("implied_prob_away", 0.30))
    imp_d = float(features.get("implied_prob_draw", max(0.05, 1.0 - imp_h - imp_a)))
    mkt = power_devig(np.array([[imp_h, imp_a, imp_d]]))[0]

    return {
        "ml_ensemble_calibrated": _fmt(p_ens),
        "ml_lgbm_calibrated": _fmt(p_lgb),
        "ml_logreg": _fmt(p_lr),
        "market_devigged": _fmt(mkt),
    }


def _score_prediction(
    prob_home: float, prob_draw: float, prob_away: float, actual_outcome: str
) -> dict[str, float]:
    """Compute proper scoring metrics (RPS, Brier, Log-Loss, Hit) for a single match."""
    # Map actual_outcome -> 0=home_win, 1=away_win, 2=draw
    label_map = {"home_win": 0, "away_win": 1, "draw": 2}
    y_val = label_map[actual_outcome]
    probs_012 = np.array([[prob_home, prob_away, prob_draw]], dtype=float)
    probs_012 = np.clip(probs_012, 1e-6, 1.0)
    probs_012 = probs_012 / probs_012.sum(axis=1, keepdims=True)

    rps = float(rps_per_match(np.array([y_val]), probs_012)[0])
    one_hot = np.zeros(3, dtype=float)
    one_hot[y_val] = 1.0
    brier = float(np.sum((probs_012[0] - one_hot) ** 2))
    ll = float(-math.log(float(probs_012[0, y_val])))

    pred_idx = int(np.argmax(probs_012[0]))
    hit = 1.0 if pred_idx == y_val else 0.0
    return {
        "rps": round(rps, 5),
        "brier": round(brier, 5),
        "log_loss": round(ll, 5),
        "hit": hit,
    }


def _init_ledger(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS eval_ledger (
            match_id VARCHAR,
            match_date VARCHAR,
            predictor VARCHAR,
            mode VARCHAR,
            logged_at_utc VARCHAR,
            home_team VARCHAR,
            away_team VARCHAR,
            prob_home DOUBLE,
            prob_draw DOUBLE,
            prob_away DOUBLE,
            verdict VARCHAR,
            notes VARCHAR,
            actual_home_score INTEGER,
            actual_away_score INTEGER,
            actual_outcome VARCHAR,
            settled_at_utc VARCHAR,
            rps DOUBLE,
            brier DOUBLE,
            log_loss DOUBLE,
            hit DOUBLE
        )
        """
    )
    # Migrate legacy 8-column table seamlessly if present
    cols = {r[0] for r in con.execute("DESCRIBE eval_ledger").fetchall()}
    migrations = {
        "match_id": "VARCHAR",
        "match_date": "VARCHAR",
        "predictor": "VARCHAR",
        "mode": "VARCHAR",
        "actual_home_score": "INTEGER",
        "actual_away_score": "INTEGER",
        "actual_outcome": "VARCHAR",
        "settled_at_utc": "VARCHAR",
        "rps": "DOUBLE",
        "brier": "DOUBLE",
        "log_loss": "DOUBLE",
        "hit": "DOUBLE",
    }
    for col, dtype in migrations.items():
        if col not in cols:
            con.execute(f"ALTER TABLE eval_ledger ADD COLUMN {col} {dtype}")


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

    models = _score_models_on_features(features)
    ens = models["ml_ensemble_calibrated"]
    return {
        "match": f"{h_name} vs {a_name}",
        "home_team": h_name,
        "away_team": a_name,
        "probabilities": ens["probabilities"],
        "predicted_outcome": ens["predicted_outcome"],
        "confidence": ens["confidence"],
        "features_used": features,
        "model": "YFoot-Lite Graph-7 Calibrated Ensemble",
        "all_models": models,
    }


@mcp.tool()
def yfoot_get_blind_fixtures(limit: int = 12, offset: int = 0) -> dict[str, Any]:
    """
    Return held-out historical Premier League fixtures (2024-2025) with STRICTLY
    pre-match data only. Scores and outcomes are completely stripped to enable
    leak-free blind evaluation of an MCP harness LLM vs ML models.
    """
    con = _connect_warehouse()
    try:
        rows = con.execute(
            """
            SELECT
                match_id,
                CAST(date_dt AS VARCHAR) AS match_date,
                home_name,
                away_name,
                home_elo,
                away_elo,
                elo_difference,
                form_3_diff,
                form_5_diff,
                implied_prob_home,
                implied_prob_draw,
                implied_prob_away,
                graph_pagerank_home,
                graph_pagerank_away,
                graph_pagerank_diff,
                graph_strength_diff
            FROM mart_match_features
            WHERE CAST(date_dt AS DATE) >= DATE '2024-11-01'
            ORDER BY date_dt ASC, match_id ASC
            LIMIT ? OFFSET ?
            """,
            [max(1, min(int(limit), 30)), max(0, int(offset))],
        ).fetchall()

        fixtures = []
        for r in rows:
            match_id, dt_s, h_name, a_name = str(r[0]), str(r[1])[:10], r[2], r[3]
            features = {
                "elo_difference": round(float(r[6]), 2),
                "form_3_diff": round(float(r[7]), 3),
                "form_5_diff": round(float(r[8]), 3),
                "implied_prob_home": round(float(r[9]), 4),
                "implied_prob_draw": round(float(r[10]), 4),
                "implied_prob_away": round(float(r[11]), 4),
                "graph_pagerank_diff": round(float(r[14]), 5),
                "graph_strength_diff": round(float(r[15]), 3),
            }
            fixtures.append(
                {
                    "match_id": match_id,
                    "match_date": dt_s,
                    "home_team": h_name,
                    "away_team": a_name,
                    "home_elo": round(float(r[4]), 1),
                    "away_elo": round(float(r[5]), 1),
                    "prematch_features": features,
                    "home_last_5_prematch": _recent_matches_before(con, h_name, dt_s, 5),
                    "away_last_5_prematch": _recent_matches_before(con, a_name, dt_s, 5),
                    "ml_and_market_baselines": _score_models_on_features(features, strict_oos=True),
                }
            )
    finally:
        con.close()

    return {
        "blind_protocol": "STRICT PRE-MATCH ONLY — scores and outcomes withheld until settlement",
        "count": len(fixtures),
        "fixtures": fixtures,
    }


@mcp.tool()
def yfoot_predict_match_models(
    match_id: Optional[str] = None,
    home_team: Optional[str] = None,
    away_team: Optional[str] = None,
) -> dict[str, Any]:
    """
    Evaluate all ML baselines (Graph-7 Ensemble, LightGBM, LogReg) and the
    power-devigged Bookmaker Market on either a historical `match_id` (strictly
    pre-match features) or a live `(home_team, away_team)` pair.
    """
    if match_id:
        con = _connect_warehouse()
        try:
            r = con.execute(
                """
                SELECT
                    match_id, CAST(date_dt AS VARCHAR), home_name, away_name,
                    elo_difference, form_3_diff, form_5_diff,
                    implied_prob_home, implied_prob_draw, implied_prob_away,
                    graph_pagerank_diff, graph_strength_diff
                FROM mart_match_features
                WHERE match_id = ?
                LIMIT 1
                """,
                [match_id],
            ).fetchone()
        finally:
            con.close()
        if not r:
            raise ValueError(f"match_id '{match_id}' not found in warehouse.")
        features = {
            "elo_difference": round(float(r[4]), 2),
            "form_3_diff": round(float(r[5]), 3),
            "form_5_diff": round(float(r[6]), 3),
            "implied_prob_home": round(float(r[7]), 4),
            "implied_prob_draw": round(float(r[8]), 4),
            "implied_prob_away": round(float(r[9]), 4),
            "graph_pagerank_diff": round(float(r[10]), 5),
            "graph_strength_diff": round(float(r[11]), 3),
        }
        return {
            "match_id": str(r[0]),
            "match_date": str(r[1])[:10],
            "home_team": r[2],
            "away_team": r[3],
            "features_used": features,
            "models": _score_models_on_features(features),
        }

    if not home_team or not away_team:
        raise ValueError("Provide either `match_id` or both `home_team` and `away_team`.")
    pred = yfoot_predict_match(home_team=home_team, away_team=away_team)
    return {
        "match_id": f"live:{datetime.now(timezone.utc).strftime('%Y-%m-%d')}:{pred['home_team']}:{pred['away_team']}",
        "match_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "home_team": pred["home_team"],
        "away_team": pred["away_team"],
        "features_used": pred["features_used"],
        "models": pred["all_models"],
    }


@mcp.tool()
def yfoot_fetch_live_intel(home_team: str, away_team: str) -> dict[str, Any]:
    """
    Fetch latest live pre-match team news & injury context via Tavily (if TAVILY_API_KEY
    is set) or DuckDuckGo, then sanitize snippets through deterministic EntitySanitizer.
    """
    query = f"{home_team} vs {away_team} Premier League injury news lineup preview"
    snippets: list[str] = []
    source = "offline-fallback"

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            import httpx

            resp = httpx.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": query, "max_results": 4, "search_depth": "basic"},
                timeout=8.0,
            )
            if resp.status_code == 200:
                for item in resp.json().get("results", []):
                    title = item.get("title", "")
                    content = item.get("content", "")[:240]
                    snippets.append(f"{title}: {content}")
                source = "tavily-live"
        except Exception:
            pass

    if not snippets:
        try:
            from duckduckgo_search import DDGS  # type: ignore

            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=4):
                    snippets.append(f"{r.get('title', '')}: {r.get('body', '')[:240]}")
            if snippets:
                source = "duckduckgo-live"
        except Exception:
            pass

    raw_blob = "\n".join(snippets) if snippets else (
        f"No live web snippets available (offline mode). Rely on calibrated Elo, form, and temporal graph signals for {home_team} vs {away_team}."
    )
    sanitized = EntitySanitizer.sanitize(home_team, raw_blob)
    sanitized = EntitySanitizer.sanitize(away_team, sanitized)

    return {
        "match": f"{home_team} vs {away_team}",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "snippet_count": len(snippets),
        "sanitized_intel": sanitized,
    }


@mcp.tool()
def yfoot_log_prediction(
    home_team: str,
    away_team: str,
    prob_home: float,
    prob_draw: float,
    prob_away: float,
    verdict: str,
    notes: str = "",
    predictor: str = "demo_agent",
    match_id: str = "",
    match_date: str = "",
    mode: str = "live",
) -> dict[str, Any]:
    """
    Persist a match forecast to the isolated DuckDB evaluation ledger.
    Idempotent on `(match_id, predictor)` when `match_id` is provided.
    """
    total_p = float(prob_home) + float(prob_draw) + float(prob_away)
    if total_p <= 0:
        raise ValueError("Probabilities must sum to a positive value.")
    ph, pd_val, pa = float(prob_home) / total_p, float(prob_draw) / total_p, float(prob_away) / total_p

    if not match_date:
        match_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not match_id:
        match_id = f"{mode}:{match_date}:{home_team}:{away_team}"

    con = duckdb.connect(str(LEDGER_PATH))
    try:
        _init_ledger(con)
        ts = datetime.now(timezone.utc).isoformat()
        con.execute(
            "DELETE FROM eval_ledger WHERE match_id = ? AND predictor = ?",
            [match_id, predictor],
        )
        con.execute(
            """
            INSERT INTO eval_ledger (
                match_id, match_date, predictor, mode, logged_at_utc,
                home_team, away_team, prob_home, prob_draw, prob_away,
                verdict, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                match_id, match_date, predictor, mode, ts,
                home_team, away_team, round(ph, 4), round(pd_val, 4), round(pa, 4),
                verdict, notes,
            ],
        )
        total = int(con.execute("SELECT COUNT(*) FROM eval_ledger").fetchone()[0])
    finally:
        con.close()
    return {
        "status": "logged",
        "match_id": match_id,
        "predictor": predictor,
        "logged_at_utc": ts,
        "total_entries": total,
    }


@mcp.tool()
def yfoot_settle_predictions(
    manual_results: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Results-Settlement Agent: confronts all unsettled predictions in `eval_ledger`
    against real match outcomes (from `fact_match` in DuckDB for historical blind
    matches, or optional `manual_results` / live scores) and computes RPS, Brier,
    Log-Loss, and Accuracy.
    """
    if not LEDGER_PATH.exists():
        return {"settled_now": 0, "total_settled": 0, "message": "No ledger found yet."}

    con_wh = _connect_warehouse()
    try:
        wh_rows = con_wh.execute(
            "SELECT match_id, home_score, away_score FROM fact_match WHERE home_score IS NOT NULL AND away_score IS NOT NULL"
        ).fetchall()
    finally:
        con_wh.close()

    ground_truth: dict[str, tuple[int, int]] = {
        str(mid): (int(hs), int(as_)) for mid, hs, as_ in wh_rows
    }
    if manual_results:
        for item in manual_results:
            ground_truth[str(item["match_id"])] = (
                int(item["home_score"]),
                int(item["away_score"]),
            )

    con = duckdb.connect(str(LEDGER_PATH))
    settled_now = 0
    try:
        _init_ledger(con)
        unsettled = con.execute(
            """
            SELECT match_id, predictor, prob_home, prob_draw, prob_away
            FROM eval_ledger
            WHERE actual_outcome IS NULL
            """
        ).fetchall()

        now_ts = datetime.now(timezone.utc).isoformat()
        for mid, predictor, ph, pd_val, pa in unsettled:
            key = str(mid)
            if key not in ground_truth:
                continue
            hs, as_ = ground_truth[key]
            actual = "home_win" if hs > as_ else ("away_win" if as_ > hs else "draw")
            scores = _score_prediction(float(ph), float(pd_val), float(pa), actual)
            con.execute(
                """
                UPDATE eval_ledger
                SET actual_home_score = ?,
                    actual_away_score = ?,
                    actual_outcome = ?,
                    settled_at_utc = ?,
                    rps = ?,
                    brier = ?,
                    log_loss = ?,
                    hit = ?
                WHERE match_id = ? AND predictor = ?
                """,
                [
                    hs, as_, actual, now_ts,
                    scores["rps"], scores["brier"], scores["log_loss"], scores["hit"],
                    mid, predictor,
                ],
            )
            settled_now += 1

        total_settled = int(
            con.execute("SELECT COUNT(*) FROM eval_ledger WHERE actual_outcome IS NOT NULL").fetchone()[0]
        )
        total_open = int(
            con.execute("SELECT COUNT(*) FROM eval_ledger WHERE actual_outcome IS NULL").fetchone()[0]
        )
    finally:
        con.close()

    return {
        "settled_now": settled_now,
        "total_settled": total_settled,
        "total_open": total_open,
    }


@mcp.tool()
def yfoot_leaderboard(mode: Optional[str] = None) -> dict[str, Any]:
    """
    Return the Head-to-Head Arena Leaderboard ranking all predictors (Harness LLM
    MCP Agent vs Calibrated ML Models vs Bookmaker Market) by Mean RPS (lower is better).
    """
    if not LEDGER_PATH.exists():
        return {"standings": [], "settled_matches": 0, "audit_rows": []}

    con = duckdb.connect(str(LEDGER_PATH), read_only=True)
    try:
        where_clause = "WHERE actual_outcome IS NOT NULL"
        params: list[Any] = []
        if mode:
            where_clause += " AND mode = ?"
            params.append(mode)

        standings_rows = con.execute(
            f"""
            SELECT
                COALESCE(predictor, 'unknown') AS predictor,
                COUNT(*) AS matches,
                ROUND(AVG(rps), 5) AS mean_rps,
                ROUND(AVG(log_loss), 5) AS mean_log_loss,
                ROUND(AVG(brier), 5) AS mean_brier,
                ROUND(AVG(hit) * 100.0, 2) AS accuracy_pct
            FROM eval_ledger
            {where_clause}
            GROUP BY COALESCE(predictor, 'unknown')
            ORDER BY mean_rps ASC, mean_log_loss ASC
            """,
            params,
        ).fetchall()

        audit_rows = con.execute(
            f"""
            SELECT
                match_id, match_date, home_team, away_team, predictor, mode,
                prob_home, prob_draw, prob_away, verdict,
                actual_home_score, actual_away_score, actual_outcome,
                rps, log_loss, brier, hit, notes
            FROM eval_ledger
            {where_clause}
            ORDER BY match_date ASC, match_id ASC, predictor ASC
            """,
            params,
        ).fetchall()
    finally:
        con.close()

    standings_cols = ["predictor", "matches", "mean_rps", "mean_log_loss", "mean_brier", "accuracy_pct"]
    standings = []
    for rank, row in enumerate(standings_rows, start=1):
        entry = {"rank": rank, **dict(zip(standings_cols, row))}
        standings.append(entry)

    audit_cols = [
        "match_id", "match_date", "home_team", "away_team", "predictor", "mode",
        "prob_home", "prob_draw", "prob_away", "verdict",
        "actual_home_score", "actual_away_score", "actual_outcome",
        "rps", "log_loss", "brier", "hit", "notes",
    ]
    audit = [dict(zip(audit_cols, r)) for r in audit_rows]
    unique_matches = len({r["match_id"] for r in audit})

    return {
        "settled_matches": unique_matches,
        "standings": standings,
        "audit_rows": audit,
    }


@mcp.tool()
def yfoot_eval_summary(limit: int = 50) -> dict[str, Any]:
    """Return recent predictions stored in the isolated DuckDB evaluation ledger."""
    if not LEDGER_PATH.exists():
        return {"total_entries": 0, "recent": []}
    con = duckdb.connect(str(LEDGER_PATH), read_only=True)
    try:
        total = int(con.execute("SELECT COUNT(*) FROM eval_ledger").fetchone()[0])
        rows = con.execute(
            """
            SELECT
                logged_at_utc, match_date, predictor, mode,
                home_team, away_team, prob_home, prob_draw, prob_away,
                verdict, actual_outcome, rps, notes
            FROM eval_ledger
            ORDER BY logged_at_utc DESC
            LIMIT ?
            """,
            [max(1, min(int(limit), 200))],
        ).fetchall()
    finally:
        con.close()
    cols = [
        "logged_at_utc", "match_date", "predictor", "mode",
        "home_team", "away_team", "prob_home", "prob_draw", "prob_away",
        "verdict", "actual_outcome", "rps", "notes",
    ]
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
        "3. Call `yfoot_fetch_live_intel` for latest guarded team news & injury context.\n"
        "4. Provide a concise, grounded tactical summary without deviating by more than ±8% "
        "from the calibrated model probabilities."
    )


@mcp.prompt()
def yfoot_sota_blind_arena(limit: int = 12) -> str:
    """SOTA Blind Arena evaluation prompt for MCP-connected harness LLMs."""
    return (
        f"Run a strict pre-match blind evaluation over {limit} held-out Premier League fixtures:\n"
        "1. Call `yfoot_get_blind_fixtures(limit=...)` — scores/outcomes are withheld.\n"
        "2. For each fixture, reason over Elo diff, 3/5-match form, temporal PageRank & graph "
        "strength, recent pre-match results, and the ML/Market anchors.\n"
        "3. Produce calibrated 1X2 probabilities (home_win + draw + away_win = 1.0) with a concise "
        "tactical rationale, respecting the ±8% anti-overconfidence Bayesian guardrail.\n"
        "4. Log your forecast via `yfoot_log_prediction(predictor='antigravity-mcp-agent', mode='blind_backtest', ...)`.\n"
        "5. Call `yfoot_settle_predictions()` to confront all systems with real ground-truth results.\n"
        "6. Call `yfoot_leaderboard()` to inspect Mean RPS, Log-Loss, Brier, and Accuracy standings."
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
