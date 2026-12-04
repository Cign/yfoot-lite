"""
app/dashboard_live_v2.py
========================
YFoot Lite // Live Agent v2 — Interactive Streamlit Showcase Dashboard.

Connected directly to the FastMCP 3.x server (`mcp_server/server.py`) via
in-process `fastmcp.Client` (or Streamable HTTP when `YFOOT_MCP_URL` is set).

Tabs:
  1. Match Analysis & 1X2 Probability Simplex + Agent Brief
  2. Counterfactual What-If Lab (`@st.fragment`)
  3. Temporal Graph Explorer (NetworkX Premier League Snapshot)
  4. Temporal CV Proof & Calibration Benchmark
  5. DuckDB Prediction Eval Ledger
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


def _simplex_chart(probs: dict[str, float], home: str, away: str) -> go.Figure:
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
        yaxis_title="Calibrated Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=320,
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _graph_network_chart(db_path: Path) -> go.Figure:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_match_features ORDER BY date_dt ASC").df()
    finally:
        con.close()

    df["date_dt"] = pd.to_datetime(df["date_dt"])
    latest_dt = df["date_dt"].max() + pd.Timedelta(days=1)
    G = build_match_graph(df, latest_dt, window_days=365)
    pr = nx.pagerank(G, weight="weight", alpha=0.85) if G.number_of_edges() else {}

    id_to_name = dict(zip(df["home_team_id"], df["home_name"]))
    pos = nx.spring_layout(G, seed=42, k=0.8)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    node_text = [f"{id_to_name.get(n, str(n))} (PR={pr.get(n, 0):.4f})" for n in G.nodes()]
    node_size = [14 + pr.get(n, 0.03) * 420 for n in G.nodes()]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(width=0.6, color="rgba(120,120,120,0.35)"),
                hoverinfo="none",
            ),
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=[id_to_name.get(n, "") for n in G.nodes()],
                textposition="top center",
                hovertext=node_text,
                hoverinfo="text",
                marker=dict(size=node_size, color="#D71921", line=dict(width=1, color="#111111")),
            ),
        ]
    )
    fig.update_layout(
        title="Rolling 365-Day Premier League Directed Match Graph (Node Size = PageRank)",
        showlegend=False,
        height=520,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=45, b=10),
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
    "Calibrated Walk-Forward ML · FastMCP 3.x + Guarded Agent"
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
    st.divider()
    st.caption(f"Warehouse: `{teams_info['warehouse_matches']:,}` PL matches · `{teams_info['count']}` teams")
    st.caption("MCP Transport: `FastMCP in-process` (or `YFOOT_MCP_URL`)")

if home_team == away_team:
    st.info("Select two distinct teams in the sidebar to run a match analysis.")
    st.stop()

analysis = asyncio.run(
    analyze_fixture(home_team, away_team, context_note=context_note, log_to_ledger=log_btn)
)
pred = analysis["prediction"]
probs = pred["probabilities"]
feats = pred["features_used"]

if log_btn:
    st.toast(f"Logged {home_team} vs {away_team} to DuckDB Eval Ledger.")

tab_live, tab_whatif, tab_graph, tab_proof, tab_ledger = st.tabs(
    [
        "Live Agent v2",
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
        st.plotly_chart(_simplex_chart(probs, home_team, away_team), use_container_width=True)
    with right:
        st.subheader("Guarded Agent Synthesis")
        st.markdown(analysis["analyst_brief"])
        st.caption(
            f"Backend: `{analysis['synthesis_backend']}` · "
            f"Confidence Anchor Triggered: `{analysis['guardrails']['guardrail_triggered']}`"
        )

    h_col, a_col = st.columns(2)
    with h_col:
        st.markdown(f"**{home_team} — Last 5 Matches**")
        st.dataframe(pd.DataFrame(analysis["home_history"]["recent_matches"]), hide_index=True, use_container_width=True)
    with a_col:
        st.markdown(f"**{away_team} — Last 5 Matches**")
        st.dataframe(pd.DataFrame(analysis["away_history"]["recent_matches"]), hide_index=True, use_container_width=True)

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
        )
        form_override = w2.slider(
            "5-Match Form Diff (pts/match)",
            min_value=-3.0,
            max_value=3.0,
            value=float(feats["form_5_diff"]),
            step=0.2,
        )
        pr_override = w3.slider(
            "Temporal PageRank Diff",
            min_value=-0.06,
            max_value=0.06,
            value=float(feats["graph_pagerank_diff"]),
            step=0.002,
            format="%.4f",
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
        st.plotly_chart(_simplex_chart(cf_pred["probabilities"], home_team, away_team), use_container_width=True)

    whatif_panel()

with tab_graph:
    st.plotly_chart(_graph_network_chart(yfoot_srv.DB_PATH), use_container_width=True)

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
    summary = _call_mcp("yfoot_eval_summary", {"limit": 50})
    st.metric("Total Logged Forecasts", summary["total_entries"])
    if summary["recent"]:
        st.dataframe(pd.DataFrame(summary["recent"]), hide_index=True, use_container_width=True)
    else:
        st.info("No forecasts logged yet. Click **Log Forecast to Eval Ledger** in the sidebar.")
