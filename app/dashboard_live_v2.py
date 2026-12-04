"""
app/dashboard_live_v2.py
========================
YFoot Lite // Live Agent v2 — Interactive Streamlit Showcase Dashboard.

Built with modern Streamlit 1.68+ patterns:
  - Top-level `st.segmented_control` navigation (lazy view execution: only the active view runs)
  - Centralized `st.session_state` & callback-driven state machine for the Match Predictor
  - Dirty/unsynced detection, disabled button guards, idempotent ledger logging, and `st.status` MCP traces
  - `@st.cache_data` on warehouse/ESPN/graph reads for instant navigation
  - Zero deprecated `use_container_width`; uses `width="stretch"`, `st.badge`, `st.pills`,
    `st.metric(..., border=True)`, `st.column_config.ProgressColumn`, and Material Symbols icons.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from fastmcp import Client

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.demo_agent import _extract_json_content, analyze_fixture
from etl.graph_features import build_match_graph
from mcp_server import server as yfoot_srv

REPORT_PATH = ROOT_DIR / "models_v2" / "benchmark_v2_report.json"

MODEL_ORDER = [
    "ai_agent_guarded",
    "ml_ensemble_calibrated",
    "ml_lgbm_calibrated",
    "ml_logreg",
    "market_devigged",
]

MODEL_LABELS = {
    "ai_agent_guarded": "AI Agent (Live Intel + Guardrails)",
    "ml_ensemble_calibrated": "Graph-7 Ensemble (Calibrated)",
    "ml_lgbm_calibrated": "LightGBM (Calibrated)",
    "ml_logreg": "Logistic Regression",
    "market_devigged": "Elo / Market Prior",
}

MODEL_SHORT = {
    "ai_agent_guarded": "AI Agent",
    "ml_ensemble_calibrated": "Graph-7 Ensemble",
    "ml_lgbm_calibrated": "LightGBM",
    "ml_logreg": "LogReg",
    "market_devigged": "Market Prior",
}

NAV_VIEWS = [
    "Match predictor",
    "AI Agent studio",
    "Arena leaderboard",
    "Cohort insights",
    "What-if lab",
    "Temporal graph",
    "CV & ledger",
]

st.set_page_config(
    page_title="YFoot Lite // Live Agent v2",
    page_icon=":material/sports_soccer:",
    layout="wide",
)


# ──────────────────────────────────────────────────────────────────────────────
#  MCP CLIENT & CACHED READ HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _call_mcp(tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    mcp_url = os.getenv("YFOOT_MCP_URL", "").strip()
    target: Any = mcp_url if mcp_url else yfoot_srv.mcp

    async def _run() -> dict[str, Any]:
        async with Client(target) as client:
            res = await client.call_tool(tool_name, args or {})
            return _extract_json_content(res)

    return asyncio.run(_run())


@st.cache_data(ttl=300, show_spinner=False)
def _get_teams_cached() -> dict[str, Any]:
    return _call_mcp("yfoot_list_teams")


@st.cache_data(ttl=180, show_spinner=False)
def _get_live_fixtures_cached() -> dict[str, Any]:
    return _call_mcp("yfoot_live_fixtures")


@st.cache_data(ttl=60, show_spinner=False)
def _get_leaderboard_cached() -> dict[str, Any]:
    return _call_mcp("yfoot_leaderboard")


@st.cache_data(ttl=60, show_spinner=False)
def _get_eval_summary_cached(limit: int = 100) -> dict[str, Any]:
    return _call_mcp("yfoot_eval_summary", {"limit": limit})


@st.cache_data(ttl=300, show_spinner=False)
def _load_graph_snapshot(db_path_str: str) -> dict[str, Any]:
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_match_features ORDER BY date_dt ASC").df()
    finally:
        con.close()

    df["date_dt"] = pd.to_datetime(df["date_dt"])
    latest_dt = df["date_dt"].max() + pd.Timedelta(days=1)
    G = build_match_graph(df, latest_dt, window_days=365)
    pr = nx.pagerank(G, weight="weight", alpha=0.85) if G.number_of_edges() else {}
    out_str = dict(G.out_degree(weight="weight")) if G.number_of_edges() else {}
    pos = nx.spring_layout(G, seed=42, k=1.15) if G.number_of_nodes() else {}

    id_to_name = dict(zip(df["home_team_id"], df["home_name"]))
    id_to_name.update(dict(zip(df["away_team_id"], df["away_name"])))

    edges = [(pos[u][0], pos[u][1], pos[v][0], pos[v][1]) for u, v in G.edges()]
    nodes = [
        {
            "name": id_to_name.get(n, str(n)),
            "x": float(pos[n][0]),
            "y": float(pos[n][1]),
            "pagerank": round(float(pr.get(n, 0.0)), 5),
            "out_strength": round(float(out_str.get(n, 0.0)), 2),
        }
        for n in G.nodes()
    ]
    return {"edges": edges, "nodes": nodes}


# ──────────────────────────────────────────────────────────────────────────────
#  CHART & ANALYTICS BUILDERS
# ──────────────────────────────────────────────────────────────────────────────

def _simplex_chart(probs: dict[str, float], home: str, away: str, title: str = "") -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=[f"{home} (1)", "Draw (X)", f"{away} (2)"],
            y=[probs["home_win"] * 100, probs["draw"] * 100, probs["away_win"] * 100],
            text=[
                f"{probs['home_win']*100:.1f}%",
                f"{probs['draw']*100:.1f}%",
                f"{probs['away_win']*100:.1f}%",
            ],
            textposition="outside",
            marker_color=["#18181B", "#71717A", "#C8161D"],
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=310,
        margin=dict(l=20, r=20, t=36 if title else 22, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _multi_model_comparison_chart(
    all_models: dict[str, dict[str, Any]], home: str, away: str
) -> go.Figure:
    keys = [k for k in MODEL_ORDER if k in all_models]
    names = [MODEL_SHORT.get(k, k) for k in keys]

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"{home} (1)",
                x=names,
                y=[all_models[k]["probabilities"]["home_win"] * 100 for k in keys],
                text=[f"{all_models[k]['probabilities']['home_win']*100:.1f}%" for k in keys],
                textposition="outside",
                marker_color="#18181B",
            ),
            go.Bar(
                name="Draw (X)",
                x=names,
                y=[all_models[k]["probabilities"]["draw"] * 100 for k in keys],
                text=[f"{all_models[k]['probabilities']['draw']*100:.1f}%" for k in keys],
                textposition="outside",
                marker_color="#71717A",
            ),
            go.Bar(
                name=f"{away} (2)",
                x=names,
                y=[all_models[k]["probabilities"]["away_win"] * 100 for k in keys],
                text=[f"{all_models[k]['probabilities']['away_win']*100:.1f}%" for k in keys],
                textposition="outside",
                marker_color="#C8161D",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=f"1X2 probability comparison — {home} vs {away}",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 105]),
        height=355,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _build_graph_figure(
    snapshot: dict[str, Any], home_team: str, away_team: str
) -> tuple[go.Figure, pd.DataFrame]:
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for x0, y0, x1, y1 in snapshot["edges"]:
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    nodes = snapshot["nodes"]
    node_colors = [
        "#18181B" if n["name"] == home_team else ("#C8161D" if n["name"] == away_team else "#71717A")
        for n in nodes
    ]
    node_sizes = [16 + n["pagerank"] * 440 for n in nodes]
    node_hover = [
        f"{n['name']}<br>PageRank: {n['pagerank']:.4f}<br>Out-strength: {n['out_strength']:.1f}"
        for n in nodes
    ]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=0.7, color="rgba(120,120,120,0.32)"),
                hoverinfo="none",
            ),
            go.Scatter(
                x=[n["x"] for n in nodes],
                y=[n["y"] for n in nodes],
                mode="markers+text",
                text=[n["name"] for n in nodes],
                textposition="top center",
                textfont=dict(size=11),
                hovertext=node_hover,
                hoverinfo="text",
                marker=dict(
                    size=node_sizes,
                    color=node_colors,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
            ),
        ]
    )
    fig.update_layout(
        title=f"Rolling 365-day directed match graph — Black: {home_team} · Red: {away_team}",
        showlegend=False,
        height=540,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=44, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    ranking_df = (
        pd.DataFrame(
            [
                {"Team": n["name"], "PageRank": n["pagerank"], "Out-strength": n["out_strength"]}
                for n in nodes
            ]
        )
        .sort_values("PageRank", ascending=False)
        .reset_index(drop=True)
    )
    ranking_df.index = ranking_df.index + 1
    return fig, ranking_df


def _leaderboard_rps_chart(
    standings_df: pd.DataFrame, title: str = "Head-to-head mean RPS (lower is better)"
) -> go.Figure:
    colors = [
        "#C8161D" if "agent" in str(p).lower() else ("#18181B" if "ensemble" in str(p).lower() else "#71717A")
        for p in standings_df["predictor"]
    ]
    fig = go.Figure(
        go.Bar(
            x=standings_df["predictor"],
            y=standings_df["mean_rps"],
            text=[f"{v:.4f}" for v in standings_df["mean_rps"]],
            textposition="outside",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Mean RPS",
        height=340,
        margin=dict(l=20, r=20, t=42, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _cumulative_rps_chart(audit_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for predictor, grp in audit_df.groupby("predictor"):
        g = grp.sort_values(["match_date", "match_id"]).reset_index(drop=True)
        cum_rps = g["rps"].expanding().mean()
        width = 3.0 if "agent" in str(predictor).lower() or "market" in str(predictor).lower() else 1.6
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(g) + 1)),
                y=cum_rps,
                mode="lines+markers" if len(g) <= 25 else "lines",
                name=str(predictor),
                line=dict(width=width),
            )
        )
    fig.update_layout(
        title="Cumulative mean RPS across settled matches (lower is better)",
        xaxis_title="Match # (chronological)",
        yaxis_title="Running mean RPS",
        height=340,
        margin=dict(l=20, r=20, t=42, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _compute_cohort_standings(audit_df: pd.DataFrame, n_matches: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered_ids = (
        audit_df[["match_id", "match_date"]]
        .drop_duplicates()
        .sort_values(["match_date", "match_id"])["match_id"]
        .head(n_matches)
        .tolist()
    )
    sub = audit_df[audit_df["match_id"].isin(ordered_ids)].copy()
    agg = (
        sub.groupby("predictor", as_index=False)
        .agg(
            matches=("rps", "count"),
            mean_rps=("rps", "mean"),
            mean_log_loss=("log_loss", "mean"),
            mean_brier=("brier", "mean"),
            accuracy_pct=("hit", lambda s: float(s.mean()) * 100.0),
        )
        .sort_values(["mean_rps", "mean_log_loss"])
        .reset_index(drop=True)
    )
    agg.insert(0, "rank", range(1, len(agg) + 1))
    for c in ["mean_rps", "mean_log_loss", "mean_brier"]:
        agg[c] = agg[c].round(5)
    agg["accuracy_pct"] = agg["accuracy_pct"].round(2)
    return agg, sub


def _parse_teams_from_prompt(prompt: str, teams: list[str]) -> tuple[str | None, str | None]:
    low = prompt.lower()
    aliases = {
        "man city": "Man City",
        "city": "Man City",
        "man utd": "Manchester United",
        "man united": "Manchester United",
        "united": "Manchester United",
        "spurs": "Tottenham Hotspur",
        "wolves": "Wolverhampton Wanderers",
        "forest": "Nottingham Forest",
        "villa": "Aston Villa",
        "palace": "Crystal Palace",
        "west ham": "West Ham United",
        "newcastle": "Newcastle United",
        "brighton": "Brighton & Hove Albion",
        "bournemouth": "AFC Bournemouth",
        "fulham": "Fulham FC",
        "leicester": "Leicester City",
    }
    hits: list[tuple[int, str]] = []
    for t in teams:
        idx = low.find(t.lower())
        if idx != -1:
            hits.append((idx, t))
    for alias, canon in aliases.items():
        if canon in teams and not any(c == canon for _, c in hits):
            m = re.search(rf"\b{re.escape(alias)}\b", low)
            if m:
                hits.append((m.start(), canon))
    hits.sort(key=lambda x: x[0])
    unique: list[str] = []
    for _, t in hits:
        if t not in unique:
            unique.append(t)
    if len(unique) >= 2:
        return unique[0], unique[1]
    return None, None


def _execute_prediction_with_status(
    home: str, away: str, context: str, fetch_live: bool
) -> dict[str, Any]:
    """Run the full 5-model + Live Intel + Guardrails MCP pipeline with clean step feedback."""
    with st.status(f"Running MCP pipeline for {home} vs {away}...", expanded=True) as status:
        st.write(f":material/database: Fetching warehouse Elo, form & temporal PageRank for **{home}** vs **{away}**")
        st.write(":material/model_training: Evaluating 4 calibrated ML & market baselines")
        if fetch_live:
            st.write(":material/travel_explore: Fetching live Google News RSS & ESPN Premier League standings")
        else:
            st.write(":material/offline_bolt: Live web intel skipped (warehouse-only mode)")
        result = asyncio.run(
            analyze_fixture(
                home,
                away,
                context_note=context,
                log_to_ledger=False,
                fetch_live=fetch_live,
            )
        )
        src = result["live_intel"].get("source", "local")
        trig = result["guardrails"]["guardrail_triggered"]
        st.write(
            f":material/shield: Guardrails applied (`source={src}`, `confidence_anchor_clamped={trig}`)"
        )
        status.update(
            label=f"Prediction ready: {home} vs {away} ({src})",
            state="complete",
            expanded=False,
        )
    return result


# ──────────────────────────────────────────────────────────────────────────────
#  BOOT & CENTRALIZED SESSION STATE INITIALIZATION
# ──────────────────────────────────────────────────────────────────────────────

if not yfoot_srv.DB_PATH.exists() or not yfoot_srv.BUNDLE_PATH.exists():
    st.warning(
        "Warehouse or trained model bundle not found. Run `make setup` "
        "(`python -m etl.pipeline && python -m ml.modeling_v2`) first.",
        title="Setup required",
    )
    st.stop()

teams_info = _get_teams_cached()
teams: list[str] = teams_info["teams"]

default_home = "Arsenal" if "Arsenal" in teams else teams[0]
default_away = "Chelsea" if "Chelsea" in teams else (teams[1] if len(teams) > 1 else teams[0])

st.session_state.setdefault("active_view", NAV_VIEWS[0])
st.session_state.setdefault("pred_home", default_home)
st.session_state.setdefault("pred_away", default_away)
st.session_state.setdefault("pred_fetch_live", True)
st.session_state.setdefault("pred_context", "")
st.session_state.setdefault("pred_result", None)
st.session_state.setdefault("pred_signature", None)
st.session_state.setdefault("pred_auto_run", True)
st.session_state.setdefault("logged_signatures", set())
st.session_state.setdefault("agent_messages", [
    {
        "role": "assistant",
        "content": (
            "Welcome to **YFoot AI Agent Studio**. Ask me to analyze any Premier League fixture "
            "(for example, *\"Analyze Arsenal vs Chelsea\"* or *\"Predict Man City vs Liverpool\"*), "
            "or ask *\"Who leads the 100-match Arena leaderboard?\"*."
        ),
    }
])


# ──────────────────────────────────────────────────────────────────────────────
#  CALLBACKS (RUN BEFORE SCRIPT RERUN — ZERO WIDGET KEY CONFLICTS)
# ──────────────────────────────────────────────────────────────────────────────

def _swap_teams_cb() -> None:
    st.session_state["pred_home"], st.session_state["pred_away"] = (
        st.session_state["pred_away"],
        st.session_state["pred_home"],
    )
    st.session_state["live_fixture_pill"] = None


def _select_live_pill_cb(fixture_map: dict[str, tuple[str, str]]) -> None:
    picked = st.session_state.get("live_fixture_pill")
    if picked and picked in fixture_map:
        h, a = fixture_map[picked]
        st.session_state["pred_home"] = h
        st.session_state["pred_away"] = a
        st.session_state["pred_auto_run"] = True


def _clear_context_cb() -> None:
    st.session_state["pred_context"] = ""


def _refresh_live_caches_cb() -> None:
    _get_live_fixtures_cached.clear()
    _get_leaderboard_cached.clear()
    _get_eval_summary_cached.clear()
    yfoot_srv._CACHE._store.clear()
    st.session_state["pred_auto_run"] = True


# ──────────────────────────────────────────────────────────────────────────────
#  SIDEBAR & HEADER NAVIGATION
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.subheader("System overview")
    st.metric("Warehouse matches", f"{teams_info['warehouse_matches']:,}", border=True)
    st.metric("Canonical teams", f"{teams_info['count']}", border=True)
    st.space("small")
    st.caption("Live data sources (zero-key)")
    st.markdown(
        ":green-badge[Google News RSS] :green-badge[ESPN PL API] :blue-badge[FastMCP 3.x]"
    )
    st.space("small")
    st.button(
        "Refresh live data caches",
        icon=":material/refresh:",
        on_click=_refresh_live_caches_cb,
        width="stretch",
        key="sidebar_refresh_btn",
    )

header_left, header_right = st.columns([3.0, 1.2], vertical_alignment="bottom")
with header_left:
    st.title("YFoot Lite // Live Agent v2")
    st.caption(
        "Medallion DuckDB ETL · Conservative temporal graph features · "
        "Calibrated walk-forward ML · FastMCP 3.x & live intel arena"
    )
with header_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge("Live v2", icon=":material/bolt:", color="red")
        st.badge("Zero-key MCP", icon=":material/hub:", color="green")

active_view = st.segmented_control(
    "Workspace view",
    options=NAV_VIEWS,
    key="active_view",
    label_visibility="collapsed",
    width="stretch",
)
if not active_view:
    active_view = NAV_VIEWS[0]


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 1: INTERACTIVE MATCH PREDICTOR (STATEFUL & MULTI-MODEL)
# ──────────────────────────────────────────────────────────────────────────────

if active_view == "Match predictor":
    live_sb = _get_live_fixtures_cached()
    pl_live = [f for f in live_sb.get("fixtures", []) if f.get("in_warehouse")]
    fixture_map: dict[str, tuple[str, str]] = {
        f"{f['home_team']} vs {f['away_team']} ({f['date']})": (f["home_team"], f["away_team"])
        for f in pl_live
    }

    with st.container(border=True):
        top_row_l, top_row_r = st.columns([2.4, 1.0], vertical_alignment="center")
        with top_row_l:
            st.subheader("Matchup studio")
        with top_row_r:
            cur_sig = (
                st.session_state["pred_home"],
                st.session_state["pred_away"],
                st.session_state["pred_fetch_live"],
                st.session_state["pred_context"].strip(),
            )
            is_stale = st.session_state["pred_signature"] != cur_sig
            with st.container(horizontal=True, horizontal_alignment="right"):
                if st.session_state["pred_home"] == st.session_state["pred_away"]:
                    st.badge("Select 2 distinct teams", icon=":material/warning:", color="orange")
                elif is_stale and st.session_state["pred_result"] is not None:
                    st.badge("Selection changed", icon=":material/sync:", color="orange")
                elif st.session_state["pred_result"] is not None:
                    st.badge("Synced", icon=":material/check_circle:", color="green")

        if fixture_map:
            st.pills(
                "Upcoming Premier League fixtures (ESPN live)",
                options=list(fixture_map.keys()),
                selection_mode="single",
                key="live_fixture_pill",
                on_change=_select_live_pill_cb,
                args=(fixture_map,),
            )

        sel_h, sel_swap, sel_a, sel_live = st.columns(
            [1.6, 0.35, 1.6, 1.0], vertical_alignment="bottom"
        )
        sel_h.selectbox("Home team", teams, key="pred_home")
        sel_swap.button(
            "Swap",
            icon=":material/swap_horiz:",
            on_click=_swap_teams_cb,
            help="Swap home and away teams",
            width="stretch",
            key="swap_teams_btn",
        )
        sel_a.selectbox("Away team", teams, key="pred_away")
        sel_live.toggle("Live web intel & PL table", key="pred_fetch_live")

        ctx_col, clear_col = st.columns([4.5, 0.7], vertical_alignment="bottom")
        ctx_col.text_input(
            "Optional pre-match context note (guarded by EntitySanitizer & ±8% ConfidenceAnchor)",
            placeholder="e.g., Home team missing starting striker; midweek European travel.",
            key="pred_context",
        )
        clear_col.button(
            "Clear",
            icon=":material/close:",
            on_click=_clear_context_cb,
            disabled=not bool(st.session_state["pred_context"].strip()),
            width="stretch",
            type="tertiary",
            key="clear_ctx_btn",
        )

        # Recompute signature after widget reads
        home_team = st.session_state["pred_home"]
        away_team = st.session_state["pred_away"]
        fetch_live = st.session_state["pred_fetch_live"]
        context_note = st.session_state["pred_context"].strip()
        same_team = home_team == away_team
        current_sig = (home_team, away_team, fetch_live, context_note)
        is_stale = st.session_state["pred_signature"] != current_sig
        already_logged = current_sig in st.session_state["logged_signatures"]

        act_run, act_log, act_spacer = st.columns([1.4, 1.5, 2.1], vertical_alignment="center")
        run_clicked = act_run.button(
            "Run prediction (ML + AI Agent)" if not is_stale or st.session_state["pred_result"] is None else "Update prediction",
            icon=":material/play_arrow:",
            type="primary",
            disabled=same_team,
            width="stretch",
            key="run_pred_btn",
        )
        log_clicked = act_log.button(
            "Logged to ledger" if already_logged else "Log all 5 predictors to ledger",
            icon=":material/check_circle:" if already_logged else ":material/bookmark_add:",
            type="secondary",
            disabled=(same_team or is_stale or st.session_state["pred_result"] is None or already_logged),
            width="stretch",
            key="log_all_btn",
        )
        if is_stale and st.session_state["pred_result"] is not None and not same_team:
            act_spacer.caption(
                f"Showing previous run — click **Update prediction** for **{home_team} vs {away_team}**."
            )

    if same_team:
        st.warning(
            "Home and away teams must be different to run predictions.",
            title="Invalid matchup",
        )
    else:
        should_run = run_clicked or (
            st.session_state["pred_auto_run"] and st.session_state["pred_signature"] != current_sig
        )
        if should_run:
            st.session_state["pred_auto_run"] = False
            st.session_state["pred_result"] = _execute_prediction_with_status(
                home_team, away_team, context_note, fetch_live
            )
            st.session_state["pred_signature"] = current_sig
            st.rerun()

        if log_clicked and st.session_state["pred_result"] is not None:
            res_to_log = st.session_state["pred_result"]
            src_lbl = res_to_log["live_intel"].get("source", "local")
            for model_key, m_res in res_to_log["all_models"].items():
                mp = m_res["probabilities"]
                _call_mcp(
                    "yfoot_log_prediction",
                    {
                        "home_team": res_to_log["prediction"]["home_team"],
                        "away_team": res_to_log["prediction"]["away_team"],
                        "predictor": model_key,
                        "mode": "live",
                        "prob_home": mp["home_win"],
                        "prob_draw": mp["draw"],
                        "prob_away": mp["away_win"],
                        "verdict": m_res["predicted_outcome"],
                        "notes": f"Live Predictor UI ({src_lbl})",
                    },
                )
            st.session_state["logged_signatures"].add(current_sig)
            _get_leaderboard_cached.clear()
            _get_eval_summary_cached.clear()
            st.toast(f"Logged all 5 predictors for {home_team} vs {away_team} to Eval Ledger.", icon=":material/check_circle:")
            st.rerun()

        analysis = st.session_state["pred_result"]
        if analysis is not None:
            pred = analysis["prediction"]
            r_home = pred["home_team"]
            r_away = pred["away_team"]
            all_models = analysis["all_models"]
            feats = pred["features_used"]
            live_intel = analysis["live_intel"]

            # Consensus summary banner
            verdicts = [all_models[k]["predicted_outcome"] for k in MODEL_ORDER if k in all_models]
            top_verdict = max(set(verdicts), key=verdicts.count)
            agree_n = verdicts.count(top_verdict)
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader(f"{r_home} vs {r_away}")
                st.badge(
                    f"Consensus: {agree_n}/{len(verdicts)} pick {top_verdict.replace('_', ' ')}",
                    icon=":material/verified:",
                    color="green" if agree_n >= 4 else "orange",
                )
                st.badge(
                    f"Intel: {live_intel.get('source', 'local')}",
                    icon=":material/public:",
                    color="blue",
                )

            # Equal-height bordered KPI cards for all 5 predictors
            k_cols = st.columns(5)
            for col, key_m in zip(k_cols, MODEL_ORDER):
                m_res = all_models[key_m]
                verdict_txt = m_res["predicted_outcome"].replace("_", " ").title()
                col.metric(
                    MODEL_SHORT[key_m],
                    verdict_txt,
                    f"{m_res['confidence']*100:.1f}% conf",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )

            st.plotly_chart(
                _multi_model_comparison_chart(all_models, r_home, r_away),
                width="stretch",
                key="multi_model_comp_chart",
                alt=f"Grouped bar chart comparing 1X2 probabilities across 5 predictors for {r_home} vs {r_away}",
            )

            col_tbl, col_intel = st.columns([1.2, 1.0], gap="medium")
            with col_tbl:
                with st.container(border=True):
                    st.markdown("#### Side-by-side predictor breakdown")
                    ens_h = all_models["ml_ensemble_calibrated"]["probabilities"]["home_win"]
                    rows = []
                    for k in MODEL_ORDER:
                        m = all_models[k]
                        p = m["probabilities"]
                        rows.append(
                            {
                                "Predictor": MODEL_LABELS[k],
                                "Home (1)": p["home_win"] * 100.0,
                                "Draw (X)": p["draw"] * 100.0,
                                "Away (2)": p["away_win"] * 100.0,
                                "Verdict": m["predicted_outcome"].replace("_", " ").title(),
                                "Δ Home": f"{(p['home_win'] - ens_h)*100:+.1f}%",
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(rows),
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Home (1)": st.column_config.ProgressColumn(
                                f"{r_home} (1)", min_value=0, max_value=100, format="%.1f%%"
                            ),
                            "Draw (X)": st.column_config.ProgressColumn(
                                "Draw (X)", min_value=0, max_value=100, format="%.1f%%"
                            ),
                            "Away (2)": st.column_config.ProgressColumn(
                                f"{r_away} (2)", min_value=0, max_value=100, format="%.1f%%"
                            ),
                        },
                        alt=f"Probability table comparing 5 predictors for {r_home} vs {r_away}",
                    )

                    st.caption("Pre-match quantitative drivers")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Elo diff (H-A)": feats["elo_difference"],
                                    "Form 3 diff": feats["form_3_diff"],
                                    "Form 5 diff": feats["form_5_diff"],
                                    "PageRank diff": feats["graph_pagerank_diff"],
                                    "Graph strength diff": feats["graph_strength_diff"],
                                }
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                        alt="Pre-match quantitative feature drivers",
                    )

            with col_intel:
                with st.container(border=True):
                    st.markdown("#### AI Agent synthesis & live intel")
                    st.markdown(analysis["analyst_brief"])
                    st.caption(
                        f"Backend: `{analysis['synthesis_backend']}` · "
                        f"ConfidenceAnchor clamped: `{analysis['guardrails']['guardrail_triggered']}`"
                    )

                    stds = live_intel.get("live_standings") or {}
                    if stds.get("home") or stds.get("away"):
                        std_rows = [x for x in [stds.get("home"), stds.get("away")] if x]
                        st.caption("Live Premier League standings (ESPN)")
                        st.dataframe(
                            pd.DataFrame(std_rows),
                            hide_index=True,
                            width="stretch",
                            alt="Live Premier League table for selected teams",
                        )

                    headlines = live_intel.get("headlines") or []
                    if headlines:
                        with st.expander(f"Live headlines fetched ({len(headlines)} snippets)", expanded=False):
                            for h in headlines:
                                st.markdown(
                                    f"- **[{h.get('origin', 'Web')} · {h.get('published', '')}]** {h.get('title', '')}"
                                )

            h_col, a_col = st.columns(2, gap="medium")
            with h_col:
                with st.container(border=True):
                    st.markdown(f"**{r_home} — last 5 warehouse matches**")
                    st.dataframe(
                        pd.DataFrame(analysis["home_history"]["recent_matches"]),
                        hide_index=True,
                        width="stretch",
                        alt=f"Recent matches for {r_home}",
                    )
            with a_col:
                with st.container(border=True):
                    st.markdown(f"**{r_away} — last 5 warehouse matches**")
                    st.dataframe(
                        pd.DataFrame(analysis["away_history"]["recent_matches"]),
                        hide_index=True,
                        width="stretch",
                        alt=f"Recent matches for {r_away}",
                    )


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 2: AI AGENT STUDIO (CONVERSATIONAL MCP TRACE)
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "AI Agent studio":
    st.subheader("YFoot AI Agent studio")
    st.caption(
        "Ask about any Premier League fixture or the 100-match Arena leaderboard. "
        "Every answer executes live FastMCP tools with transparent step-by-step tracing and ±8% guardrails."
    )

    h_cur = st.session_state["pred_home"]
    a_cur = st.session_state["pred_away"]
    quick_options = [
        f"Analyze {h_cur} vs {a_cur}",
        "Predict Arsenal vs Liverpool",
        "Summarize 100-match Arena leaderboard",
    ]
    quick_prompt = st.pills(
        "Quick prompts",
        options=quick_options,
        selection_mode="single",
        key="studio_quick_pills",
    )

    for idx_m, msg in enumerate(st.session_state["agent_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "all_models" in msg:
                st.plotly_chart(
                    _multi_model_comparison_chart(msg["all_models"], msg["home"], msg["away"]),
                    width="stretch",
                    key=f"chat_comp_{idx_m}",
                    alt=f"Model comparison chart for {msg['home']} vs {msg['away']}",
                )

    user_prompt = st.chat_input("Ask YFoot Agent (e.g., 'Analyze Arsenal vs Chelsea')...")
    active_prompt = user_prompt or (
        quick_prompt
        if quick_prompt and st.session_state.get("last_quick_prompt") != quick_prompt
        else None
    )

    if active_prompt:
        if quick_prompt and not user_prompt:
            st.session_state["last_quick_prompt"] = quick_prompt
        st.session_state["agent_messages"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            if "leaderboard" in active_prompt.lower() or "arena" in active_prompt.lower():
                with st.status("Calling MCP tool `yfoot_leaderboard`...", expanded=True) as status:
                    lb = _get_leaderboard_cached()
                    st.write(
                        f"Retrieved **{lb['settled_matches']}** settled fixtures across **{len(lb['standings'])}** predictors."
                    )
                    status.update(label="MCP tool trace complete", state="complete", expanded=False)

                if lb["standings"]:
                    top = lb["standings"][0]
                    lines = [
                        f"### Arena leaderboard summary ({lb['settled_matches']} settled matches)",
                        f"**Leader:** `{top['predictor']}` · Mean RPS `{top['mean_rps']:.5f}` · Accuracy `{top['accuracy_pct']:.1f}%`",
                        "",
                        "| Rank | Predictor | Mean RPS ↓ | Log-Loss ↓ | Accuracy ↑ |",
                        "| :---: | :--- | :---: | :---: | :---: |",
                    ]
                    for r in lb["standings"]:
                        lines.append(
                            f"| {r['rank']} | `{r['predictor']}` | {r['mean_rps']:.5f} | {r['mean_log_loss']:.5f} | {r['accuracy_pct']:.1f}% |"
                        )
                    reply = "\n".join(lines)
                else:
                    reply = "No settled matches in the Arena ledger yet. Run `python -m agents.results_settler`."
                st.markdown(reply)
                st.session_state["agent_messages"].append({"role": "assistant", "content": reply})
            else:
                h_parsed, a_parsed = _parse_teams_from_prompt(active_prompt, teams)
                h_use = h_parsed or h_cur
                a_use = a_parsed or a_cur
                if h_use == a_use:
                    a_use = next(t for t in teams if t != h_use)

                res_chat = _execute_prediction_with_status(h_use, a_use, "", True)
                reply = (
                    f"### {h_use} vs {a_use}\n"
                    f"{res_chat['analyst_brief']}\n\n"
                    f"*Live intel: `{res_chat['live_intel'].get('source', 'local')}` · "
                    f"Synthesis: `{res_chat['synthesis_backend']}`*"
                )
                st.markdown(reply)
                msg_idx = len(st.session_state["agent_messages"])
                st.plotly_chart(
                    _multi_model_comparison_chart(res_chat["all_models"], h_use, a_use),
                    width="stretch",
                    key=f"chat_comp_{msg_idx}",
                    alt=f"Model comparison chart for {h_use} vs {a_use}",
                )
                st.session_state["agent_messages"].append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "all_models": res_chat["all_models"],
                        "home": h_use,
                        "away": a_use,
                    }
                )

    with st.expander("Connect external harness LLMs (Antigravity / Claude Desktop / Cursor) via MCP", expanded=False):
        st.code(
            json.dumps(
                {
                    "mcpServers": {
                        "yfoot-lite": {
                            "command": str(ROOT_DIR / ".venv" / "bin" / "python"),
                            "args": ["-m", "mcp_server.server"],
                            "cwd": str(ROOT_DIR),
                        }
                    }
                },
                indent=2,
            ),
            language="json",
        )


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 3: ARENA LEADERBOARD
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "Arena leaderboard":
    st.subheader("Head-to-head arena: MCP harness LLM vs calibrated ML vs market")
    st.caption(
        "Strict pre-match blind protocol (zero leakage): predictors only see pre-match Elo, form, "
        "temporal graph features, and market priors — then the Results-Settlement Agent scores against real outcomes."
    )

    if st.button(
        "Run results-settlement agent",
        icon=":material/fact_check:",
        type="primary",
        key="settle_btn",
    ):
        with st.spinner("Settling open predictions against ground truth..."):
            settle_out = _call_mcp("yfoot_settle_predictions")
            _get_leaderboard_cached.clear()
            _get_eval_summary_cached.clear()
        st.toast(
            f"Settled {settle_out['settled_now']} new predictions "
            f"({settle_out['total_settled']} settled, {settle_out['total_open']} open).",
            icon=":material/check_circle:",
        )

    board = _get_leaderboard_cached()
    if board["standings"]:
        standings_df = pd.DataFrame(board["standings"])
        audit_df = pd.DataFrame(board["audit_rows"])

        top = standings_df.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Current #1 (mean RPS ↓)", str(top["predictor"]), border=True, height="stretch")
        k2.metric("Best mean RPS", f"{top['mean_rps']:.5f}", border=True, height="stretch")
        k3.metric("Best accuracy", f"{standings_df['accuracy_pct'].max():.1f}%", border=True, height="stretch")
        k4.metric("Settled fixtures", f"{board['settled_matches']}", border=True, height="stretch")

        st.dataframe(
            standings_df.rename(
                columns={
                    "rank": "Rank",
                    "predictor": "Predictor",
                    "matches": "Matches",
                    "mean_rps": "Mean RPS ↓",
                    "mean_log_loss": "Log-Loss ↓",
                    "mean_brier": "Brier ↓",
                    "accuracy_pct": "Accuracy (%) ↑",
                }
            ),
            hide_index=True,
            width="stretch",
            alt="Head-to-head Arena leaderboard standings",
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                _leaderboard_rps_chart(standings_df),
                width="stretch",
                key="arena_rps_bar_chart",
                alt="Bar chart of mean RPS by predictor",
            )
        with ch2:
            st.plotly_chart(
                _cumulative_rps_chart(audit_df),
                width="stretch",
                key="arena_cum_rps_chart",
                alt="Cumulative mean RPS trajectory across settled matches",
            )

        with st.expander("Match-by-match audit trail (pre-match forecasts vs real outcomes)", expanded=False):
            audit_display = audit_df.copy()
            audit_display["score"] = (
                audit_display["actual_home_score"].astype(str)
                + "-"
                + audit_display["actual_away_score"].astype(str)
            )
            st.dataframe(
                audit_display[
                    [
                        "match_date", "home_team", "away_team", "predictor",
                        "prob_home", "prob_draw", "prob_away", "verdict",
                        "score", "actual_outcome", "rps", "notes",
                    ]
                ],
                hide_index=True,
                width="stretch",
                alt="Match-by-match audit table of pre-match forecasts and real outcomes",
            )
    else:
        st.info("No settled Arena matches yet. Run `python -m agents.results_settler`.")


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 4: COHORT INSIGHTS (12 vs 50 vs 100 MATCHES)
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "Cohort insights":
    st.subheader("Multi-cohort convergence: 12 vs 50 vs 100 blind matches")
    st.caption(
        "Track how predictor rankings, Mean RPS, and Accuracy stabilize as sample size grows "
        "from a 12-match sprint to a 50-match pilot and a 100-match strictly out-of-sample benchmark."
    )

    board = _get_leaderboard_cached()
    if board["audit_rows"]:
        full_audit = pd.DataFrame(board["audit_rows"])
        total_m = int(board["settled_matches"])
        cohorts = [c for c in [12, 50, 100] if total_m >= c] or [total_m]

        selected_n = st.segmented_control(
            "Cohort window",
            options=cohorts,
            default=cohorts[-1],
            format_func=lambda n: f"{n} matches",
            key="cohort_selector",
        ) or cohorts[-1]

        conv_rows = []
        for n in cohorts:
            c_df, _ = _compute_cohort_standings(full_audit, n)
            for _, r in c_df.iterrows():
                conv_rows.append(
                    {
                        "Cohort": f"N={n}",
                        "N": n,
                        "Predictor": r["predictor"],
                        "Mean RPS": r["mean_rps"],
                        "Log-Loss": r["mean_log_loss"],
                        "Accuracy (%)": r["accuracy_pct"],
                    }
                )
        conv_df = pd.DataFrame(conv_rows)

        c_left, c_right = st.columns(2)
        with c_left:
            fig_conv = go.Figure()
            for pred_name, grp in conv_df.groupby("Predictor"):
                g = grp.sort_values("N")
                width = 3.2 if "agent" in str(pred_name).lower() or "market" in str(pred_name).lower() else 1.8
                fig_conv.add_trace(
                    go.Scatter(
                        x=g["Cohort"],
                        y=g["Mean RPS"],
                        mode="lines+markers+text",
                        text=[f"{v:.4f}" for v in g["Mean RPS"]],
                        textposition="top center",
                        name=str(pred_name),
                        line=dict(width=width),
                    )
                )
            fig_conv.update_layout(
                title="Mean RPS convergence across cohorts (12 → 50 → 100, lower is better)",
                yaxis_title="Mean RPS",
                height=360,
                margin=dict(l=20, r=20, t=42, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(
                fig_conv,
                width="stretch",
                key="cohort_convergence_rps",
                alt="Line chart showing mean RPS convergence across 12, 50, and 100 matches",
            )

        with c_right:
            sel_standings, sel_sub = _compute_cohort_standings(full_audit, selected_n)
            st.plotly_chart(
                _leaderboard_rps_chart(sel_standings, title=f"Cohort N={selected_n} — mean RPS standings"),
                width="stretch",
                key="cohort_selected_bar",
                alt=f"Bar chart of mean RPS for cohort N={selected_n}",
            )

        st.dataframe(
            sel_standings.rename(
                columns={
                    "rank": "Rank",
                    "predictor": "Predictor",
                    "matches": "Matches",
                    "mean_rps": "Mean RPS ↓",
                    "mean_log_loss": "Log-Loss ↓",
                    "mean_brier": "Brier ↓",
                    "accuracy_pct": "Accuracy (%) ↑",
                }
            ),
            hide_index=True,
            width="stretch",
            alt=f"Detailed standings for first {selected_n} matches",
        )

        ag_sub = sel_sub[sel_sub["predictor"] == "antigravity-mcp-agent"]
        mk_sub = sel_sub[sel_sub["predictor"] == "market_devigged"]
        if not ag_sub.empty and not mk_sub.empty:
            actual_draw_rate = float((ag_sub["actual_outcome"] == "draw").mean()) * 100.0
            agent_draw_prob = float(ag_sub["prob_draw"].mean()) * 100.0
            rps_edge = float(mk_sub["rps"].mean() - ag_sub["rps"].mean())
            st.info(
                f"- **Calibration vs market:** `antigravity-mcp-agent` leads devigged bookmakers by "
                f"**`{rps_edge:+.5f}` RPS** (positive = agent wins), driven by tempered probabilities on upset-prone fixtures.\n"
                f"- **Draw calibration:** Real draw frequency is **{actual_draw_rate:.1f}%** vs agent average predicted draw **{agent_draw_prob:.1f}%**.\n"
                f"- **Sample size discipline:** Small-sample volatility at `N=12` compresses into stable rankings by `N=100`.",
                title=f"Key takeaways (N={selected_n})",
            )
    else:
        st.info("No settled cohort data found. Run `python -m agents.results_settler`.")


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 5: COUNTERFACTUAL WHAT-IF LAB (`@st.fragment`)
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "What-if lab":
    h_cur = st.session_state["pred_home"]
    a_cur = st.session_state["pred_away"]
    if h_cur == a_cur:
        a_cur = next(t for t in teams if t != h_cur)

    st.subheader(f"Counterfactual what-if lab — {h_cur} vs {a_cur}")
    st.caption("Perturb Elo, 5-match form, or temporal PageRank differential to inspect calibrated sensitivity in real time.")

    base_pred = _call_mcp("yfoot_predict_match", {"home_team": h_cur, "away_team": a_cur})
    base_feats = base_pred["features_used"]

    @st.fragment
    def whatif_panel() -> None:
        with st.container(border=True):
            w1, w2, w3 = st.columns(3)
            elo_override = w1.slider(
                "Elo difference (home - away)",
                min_value=-400.0,
                max_value=400.0,
                value=float(base_feats["elo_difference"]),
                step=10.0,
                key="whatif_elo_slider",
            )
            form_override = w2.slider(
                "5-match form diff (pts/match)",
                min_value=-3.0,
                max_value=3.0,
                value=float(base_feats["form_5_diff"]),
                step=0.2,
                key="whatif_form_slider",
            )
            pr_override = w3.slider(
                "Temporal PageRank diff",
                min_value=-0.06,
                max_value=0.06,
                value=float(base_feats["graph_pagerank_diff"]),
                step=0.002,
                format="%.4f",
                key="whatif_pr_slider",
            )
        cf_pred = _call_mcp(
            "yfoot_predict_match",
            {
                "home_team": h_cur,
                "away_team": a_cur,
                "feature_overrides": {
                    "elo_difference": elo_override,
                    "form_5_diff": form_override,
                    "graph_pagerank_diff": pr_override,
                },
            },
        )
        st.plotly_chart(
            _simplex_chart(
                cf_pred["probabilities"],
                h_cur,
                a_cur,
                title="Counterfactual 1X2 probabilities",
            ),
            width="stretch",
            key="whatif_simplex_chart",
            alt=f"Counterfactual 1X2 probability simplex for {h_cur} vs {a_cur}",
        )

    whatif_panel()


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 6: TEMPORAL GRAPH EXPLORER
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "Temporal graph":
    h_cur = st.session_state["pred_home"]
    a_cur = st.session_state["pred_away"]
    snapshot = _load_graph_snapshot(str(yfoot_srv.DB_PATH))
    g_fig, pr_table = _build_graph_figure(snapshot, h_cur, a_cur)

    g_left, g_right = st.columns([1.8, 1.0], gap="medium")
    with g_left:
        st.plotly_chart(
            g_fig,
            width="stretch",
            key="temporal_graph_chart",
            alt="Directed NetworkX Premier League temporal match graph",
        )
    with g_right:
        with st.container(border=True):
            st.markdown("#### 365-day NetworkX PageRank standings")
            st.dataframe(
                pr_table,
                width="stretch",
                height=500,
                alt="365-day Premier League PageRank standings",
            )


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 7: TEMPORAL CV PROOF & EVAL LEDGER
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "CV & ledger":
    st.subheader("Leak-free chronological benchmark (walk-forward CV)")
    if REPORT_PATH.exists():
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        st.caption(
            f"Matches: `{rep['dataset_matches']}` · Held-out test window: `{rep['test_window']}` · "
            f"Split: train `{rep['split_sizes']['train']}` / cal `{rep['split_sizes']['calibration']}` / test `{rep['split_sizes']['test']}`"
        )
        rows = [{"Model": k, **v} for k, v in rep["metrics"].items()]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            alt="Walk-forward chronological benchmark metrics",
        )
    else:
        st.info("Run `python -m ml.modeling_v2` to generate `models_v2/benchmark_v2_report.json`.")

    st.space("medium")
    st.subheader("Isolated DuckDB evaluation ledger")
    summary = _get_eval_summary_cached(limit=100)
    st.metric("Total logged forecasts", summary["total_entries"], border=True)
    if summary["recent"]:
        st.dataframe(
            pd.DataFrame(summary["recent"]),
            hide_index=True,
            width="stretch",
            alt="Recent logged forecasts in isolated DuckDB evaluation ledger",
        )
    else:
        st.info("No forecasts logged yet. Click **Log all 5 predictors to ledger** in Match predictor.")
