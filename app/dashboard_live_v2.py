"""
app/dashboard_live_v2.py
========================
YFoot Lite // Live Agent v2 — Interactive Streamlit Showcase Dashboard.

Connected directly to the FastMCP 3.x server (`mcp_server/server.py`) via
in-process `fastmcp.Client` (or Streamable HTTP when `YFOOT_MCP_URL` is set).

Tabs:
  1. Live Agent v2 (1X2 Simplex + Guarded Agent Brief + Live Intel Fetch)
  2. Arena Leaderboard (Harness LLM MCP Agent vs Calibrated ML vs Bookmakers)
  3. Counterfactual What-If Lab (`@st.fragment`)
  4. Temporal Graph Explorer (NetworkX Premier League Snapshot + PageRank Table)
  5. Temporal CV Proof & Calibration Benchmark
  6. Isolated DuckDB Eval Ledger
"""

from __future__ import annotations

import asyncio
import json
import os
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

st.set_page_config(
    page_title="YFoot Lite // Live Agent v2",
    page_icon="⚽",
    layout="wide",
)


def _call_mcp(tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    mcp_url = os.getenv("YFOOT_MCP_URL", "").strip()
    target: Any = mcp_url if mcp_url else yfoot_srv.mcp

    async def _run() -> dict[str, Any]:
        async with Client(target) as client:
            res = await client.call_tool(tool_name, args or {})
            return _extract_json_content(res)

    return asyncio.run(_run())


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
            marker_color=["#1E1E1E", "#7A7A7A", "#D71921"],
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Calibrated Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=330,
        margin=dict(l=20, r=20, t=36 if title else 24, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _graph_network_chart(
    db_path: Path, home_team: str, away_team: str
) -> tuple[go.Figure, pd.DataFrame]:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_match_features ORDER BY date_dt ASC").df()
    finally:
        con.close()

    df["date_dt"] = pd.to_datetime(df["date_dt"])
    latest_dt = df["date_dt"].max() + pd.Timedelta(days=1)
    G = build_match_graph(df, latest_dt, window_days=365)
    pr = nx.pagerank(G, weight="weight", alpha=0.85) if G.number_of_edges() else {}
    out_str = dict(G.out_degree(weight="weight")) if G.number_of_edges() else {}

    id_to_name = dict(zip(df["home_team_id"], df["home_name"]))
    id_to_name.update(dict(zip(df["away_team_id"], df["away_name"])))
    pos = nx.spring_layout(G, seed=42, k=1.15) if G.number_of_nodes() else {}

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    nodes = list(G.nodes())
    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]
    node_names = [id_to_name.get(n, str(n)) for n in nodes]
    node_text = [
        f"{name}<br>PageRank: {pr.get(n, 0):.4f}<br>Out-Strength: {out_str.get(n, 0):.1f}"
        for n, name in zip(nodes, node_names)
    ]
    node_size = [16 + pr.get(n, 0.03) * 440 for n in nodes]
    node_colors = [
        "#111111" if name == home_team else ("#D71921" if name == away_team else "#6B7280")
        for name in node_names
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
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=node_names,
                textposition="top center",
                textfont=dict(size=11),
                hovertext=node_text,
                hoverinfo="text",
                marker=dict(
                    size=node_size,
                    color=node_colors,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
            ),
        ]
    )
    fig.update_layout(
        title=(
            f"Rolling 365-Day Directed Match Graph — "
            f"Black: {home_team} · Red: {away_team} (Node Size = PageRank)"
        ),
        showlegend=False,
        height=540,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=48, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    ranking_df = pd.DataFrame(
        [
            {
                "Team": name,
                "PageRank": round(float(pr.get(n, 0.0)), 5),
                "Out-Strength": round(float(out_str.get(n, 0.0)), 2),
            }
            for n, name in zip(nodes, node_names)
        ]
    ).sort_values("PageRank", ascending=False).reset_index(drop=True)
    ranking_df.index = ranking_df.index + 1

    return fig, ranking_df


def _leaderboard_rps_chart(standings_df: pd.DataFrame) -> go.Figure:
    colors = [
        "#D71921" if "agent" in str(p).lower() else ("#111111" if "ensemble" in str(p).lower() else "#7A7A7A")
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
        title="Head-to-Head Mean Ranked Probability Score (Lower is Better ↓)",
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
        width = 3.0 if "agent" in str(predictor).lower() or "ensemble" in str(predictor).lower() else 1.6
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(g) + 1)),
                y=cum_rps,
                mode="lines+markers",
                name=str(predictor),
                line=dict(width=width),
            )
        )
    fig.update_layout(
        title="Cumulative Mean RPS Trajectory Across Settled Matches (Lower is Better ↓)",
        xaxis_title="Match # (Chronological)",
        yaxis_title="Running Mean RPS",
        height=340,
        margin=dict(l=20, r=20, t=42, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
#  HEADER & SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────

st.title("YFoot Lite // Live Agent v2")
st.caption(
    "Medallion DuckDB ETL · Conservative Temporal Graph Features · "
    "Calibrated Walk-Forward ML · FastMCP 3.x + Harness LLM Arena"
)

if not yfoot_srv.DB_PATH.exists() or not yfoot_srv.BUNDLE_PATH.exists():
    st.warning(
        "Warehouse or trained model bundle not found. Run `make setup` "
        "(`python -m etl.pipeline && python -m ml.modeling_v2`) first."
    )
    st.stop()

teams_info = _call_mcp("yfoot_list_teams")
teams = teams_info["teams"]

with st.sidebar:
    st.header("Fixture Selector")
    home_team = st.selectbox("Home Team", teams, index=0)
    away_default = 1 if len(teams) > 1 else 0
    away_team = st.selectbox("Away Team", teams, index=away_default)
    context_note = st.text_area(
        "Optional Pre-Match Context (Guarded)",
        placeholder="e.g., Home team resting key midfielder after midweek European fixture.",
        height=85,
    )
    log_btn = st.button("Log Forecast to Eval Ledger", use_container_width=True)
    fetch_intel_btn = st.button("Fetch Live Web Intel (MCP)", use_container_width=True)
    st.divider()
    st.caption(f"Warehouse: `{teams_info['warehouse_matches']:,}` PL matches · `{teams_info['count']}` teams")
    st.caption("MCP Transport: `FastMCP in-process` (or `YFOOT_MCP_URL`)")

if home_team == away_team:
    st.info("Select two distinct teams in the sidebar to run a match analysis.")
    st.stop()

live_intel_blob = ""
if fetch_intel_btn:
    with st.spinner("Fetching & sanitizing live team intel via MCP..."):
        intel_res = _call_mcp("yfoot_fetch_live_intel", {"home_team": home_team, "away_team": away_team})
        live_intel_blob = intel_res.get("sanitized_intel", "")
        st.session_state["last_live_intel"] = intel_res

effective_context = context_note or live_intel_blob

analysis = asyncio.run(
    analyze_fixture(home_team, away_team, context_note=effective_context, log_to_ledger=log_btn)
)
pred = analysis["prediction"]
probs = pred["probabilities"]
feats = pred["features_used"]

if log_btn:
    st.toast(f"Logged {home_team} vs {away_team} to DuckDB Eval Ledger.")

tab_live, tab_arena, tab_whatif, tab_graph, tab_proof, tab_ledger = st.tabs(
    [
        "Live Agent v2",
        "Arena Leaderboard (Agent vs ML)",
        "Counterfactual What-If Lab",
        "Temporal Graph Explorer",
        "Temporal CV Proof",
        "Eval Ledger",
    ]
)

with tab_live:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Home Win (1)", f"{probs['home_win']*100:.1f}%")
    c2.metric("Draw (X)", f"{probs['draw']*100:.1f}%")
    c3.metric("Away Win (2)", f"{probs['away_win']*100:.1f}%")
    c4.metric("Elo Diff (H - A)", f"{feats['elo_difference']:+.1f}")

    left, right = st.columns([1.2, 1.0])
    with left:
        st.plotly_chart(
            _simplex_chart(probs, home_team, away_team, title="Calibrated 1X2 Probability Simplex"),
            use_container_width=True,
            key="live_simplex_chart",
        )
    with right:
        st.subheader("Guarded Agent Synthesis")
        st.markdown(analysis["analyst_brief"])
        st.caption(
            f"Backend: `{analysis['synthesis_backend']}` · "
            f"Confidence Anchor Triggered: `{analysis['guardrails']['guardrail_triggered']}`"
        )
        if "last_live_intel" in st.session_state:
            intel = st.session_state["last_live_intel"]
            with st.expander(f"Latest Live Intel ({intel['source']})", expanded=False):
                st.write(intel["sanitized_intel"])

    h_col, a_col = st.columns(2)
    with h_col:
        st.markdown(f"**{home_team} — Last 5 Matches**")
        st.dataframe(pd.DataFrame(analysis["home_history"]["recent_matches"]), hide_index=True, use_container_width=True)
    with a_col:
        st.markdown(f"**{away_team} — Last 5 Matches**")
        st.dataframe(pd.DataFrame(analysis["away_history"]["recent_matches"]), hide_index=True, use_container_width=True)

with tab_arena:
    st.subheader("Head-to-Head Arena: MCP Harness LLM Agent vs Calibrated ML vs Market")
    st.caption(
        "Strict pre-match blind protocol: predictors only see pre-match Elo, rolling form, "
        "temporal graph features, and market priors — then the Results-Settlement Agent confronts "
        "predictions with real match scores to compute Ranked Probability Score (RPS ↓), Log-Loss, Brier, and Accuracy."
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("Run Results-Settlement Agent", use_container_width=True, key="settle_btn"):
            settle_out = _call_mcp("yfoot_settle_predictions")
            st.toast(
                f"Settled {settle_out['settled_now']} new predictions "
                f"({settle_out['total_settled']} settled, {settle_out['total_open']} open)."
            )

    board = _call_mcp("yfoot_leaderboard")
    if board["standings"]:
        standings_df = pd.DataFrame(board["standings"])
        audit_df = pd.DataFrame(board["audit_rows"])

        top = standings_df.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Current #1 (Mean RPS ↓)", str(top["predictor"]))
        k2.metric("Best Mean RPS", f"{top['mean_rps']:.5f}")
        k3.metric("Best Accuracy", f"{standings_df['accuracy_pct'].max():.1f}%")
        k4.metric("Settled Fixtures", f"{board['settled_matches']}")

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
            use_container_width=True,
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                _leaderboard_rps_chart(standings_df),
                use_container_width=True,
                key="arena_rps_bar_chart",
            )
        with ch2:
            st.plotly_chart(
                _cumulative_rps_chart(audit_df),
                use_container_width=True,
                key="arena_cum_rps_chart",
            )

        with st.expander("Match-by-Match Audit Trail (Pre-Match Forecasts vs Real Outcomes)", expanded=False):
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
                use_container_width=True,
            )
    else:
        st.info(
            "No settled Arena matches yet. Connect an MCP harness LLM (Antigravity / Claude / Cursor) "
            "using the `yfoot_sota_blind_arena` prompt or run `python -m agents.results_settler`."
        )

with tab_whatif:
    st.subheader("Interactive Counterfactual What-If Lab")
    st.caption("Perturb Elo, recent form, or PageRank differential to inspect calibrated probability sensitivity in real time.")

    @st.fragment
    def whatif_panel() -> None:
        w1, w2, w3 = st.columns(3)
        elo_override = w1.slider(
            "Elo Difference (Home - Away)",
            min_value=-400.0,
            max_value=400.0,
            value=float(feats["elo_difference"]),
            step=10.0,
            key="whatif_elo_slider",
        )
        form_override = w2.slider(
            "5-Match Form Diff (pts/match)",
            min_value=-3.0,
            max_value=3.0,
            value=float(feats["form_5_diff"]),
            step=0.2,
            key="whatif_form_slider",
        )
        pr_override = w3.slider(
            "Temporal PageRank Diff",
            min_value=-0.06,
            max_value=0.06,
            value=float(feats["graph_pagerank_diff"]),
            step=0.002,
            format="%.4f",
            key="whatif_pr_slider",
        )
        cf_pred = _call_mcp(
            "yfoot_predict_match",
            {
                "home_team": home_team,
                "away_team": away_team,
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
                home_team,
                away_team,
                title="Counterfactual 1X2 Probabilities",
            ),
            use_container_width=True,
            key="whatif_simplex_chart",
        )

    whatif_panel()

with tab_graph:
    g_fig, pr_table = _graph_network_chart(yfoot_srv.DB_PATH, home_team, away_team)
    g_left, g_right = st.columns([1.8, 1.0])
    with g_left:
        st.plotly_chart(g_fig, use_container_width=True, key="temporal_graph_chart")
    with g_right:
        st.markdown("**365-Day NetworkX PageRank Standings**")
        st.dataframe(pr_table, use_container_width=True, height=500)

with tab_proof:
    st.subheader("Leak-Free Chronological Benchmark")
    if REPORT_PATH.exists():
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        st.caption(
            f"Matches: `{rep['dataset_matches']}` · Held-out Test Window: `{rep['test_window']}` · "
            f"Split: Train `{rep['split_sizes']['train']}` / Cal `{rep['split_sizes']['calibration']}` / Test `{rep['split_sizes']['test']}`"
        )
        rows = [{"Model": k, **v} for k, v in rep["metrics"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Run `python -m ml.modeling_v2` to generate `models_v2/benchmark_v2_report.json`.")

with tab_ledger:
    st.subheader("Isolated DuckDB Evaluation Ledger")
    summary = _call_mcp("yfoot_eval_summary", {"limit": 100})
    st.metric("Total Logged Forecasts", summary["total_entries"])
    if summary["recent"]:
        st.dataframe(pd.DataFrame(summary["recent"]), hide_index=True, use_container_width=True)
    else:
        st.info("No forecasts logged yet. Click **Log Forecast to Eval Ledger** in the sidebar.")
