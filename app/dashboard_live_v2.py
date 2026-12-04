"""
app/dashboard_live_v2.py
========================
YFoot Lite // Live Agent v2 — Interactive Streamlit Showcase Dashboard.

Built with modern Streamlit 1.68+ patterns:
  - Top-level `st.segmented_control` navigation (lazy view execution)
  - Centralized `st.session_state` & callback-driven Match Predictor
  - Live PL Pulse: dynamic Attack-vs-Defense tactical quadrant, filterable live table,
    upcoming matchday launcher & filterable injury/news stream (Google News RSS + ESPN)
  - Interactive Temporal Graph Explorer: lookback window (90d–730d), layout switcher
    (Ranked circle / Kamada-Kawai / Spring), matchup focus, edge weight filter,
    PageRank-vs-Elo overperformance scatter & mainstream explanations
  - AI Agent Studio, Head-to-Head Arena Leaderboard, Cohort Insights (12/50/100),
    What-If Lab (`@st.fragment`) & Temporal CV Proof / Eval Ledger
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import numpy as np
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
    "Live PL pulse",
    "Temporal graph",
    "AI Agent studio",
    "Arena leaderboard",
    "Cohort insights",
    "What-if lab",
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


@st.cache_data(ttl=180, show_spinner=False)
def _get_live_standings_cached() -> dict[str, Any]:
    return _call_mcp("yfoot_live_standings")


@st.cache_data(ttl=180, show_spinner=False)
def _get_live_news_cached(limit: int = 14) -> dict[str, Any]:
    return _call_mcp("yfoot_live_news", {"limit": limit})


@st.cache_data(ttl=60, show_spinner=False)
def _get_leaderboard_cached() -> dict[str, Any]:
    return _call_mcp("yfoot_leaderboard")


@st.cache_data(ttl=60, show_spinner=False)
def _get_eval_summary_cached(limit: int = 100) -> dict[str, Any]:
    return _call_mcp("yfoot_eval_summary", {"limit": limit})


@st.cache_data(ttl=300, show_spinner=False)
def _load_graph_snapshot(db_path_str: str, window_days: int = 365) -> dict[str, Any]:
    """Build a rich, leak-free directed match graph snapshot for any lookback window."""
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_match_features ORDER BY date_dt ASC").df()
    finally:
        con.close()

    df["date_dt"] = pd.to_datetime(df["date_dt"])
    latest_dt = df["date_dt"].max() + pd.Timedelta(days=1)
    start_dt = latest_dt - pd.Timedelta(days=window_days)
    G = build_match_graph(df, latest_dt, window_days=window_days)

    # Edges are Winner -> Loser; reverse for PageRank so prestige flows Loser -> Winner
    pr = nx.pagerank(G.reverse(), weight="weight", alpha=0.85) if G.number_of_edges() else {}
    out_str = dict(G.out_degree(weight="weight")) if G.number_of_edges() else {}
    in_str = dict(G.in_degree(weight="weight")) if G.number_of_edges() else {}
    try:
        btw = nx.betweenness_centrality(G, weight="weight", normalized=True) if G.number_of_edges() else {}
    except Exception:
        btw = {}

    # Latest Elo & name lookup per team_id
    id_to_name: dict[Any, str] = {}
    id_to_elo: dict[Any, float] = {}
    for _, row in df.iterrows():
        id_to_name[row["home_team_id"]] = str(row["home_name"])
        id_to_name[row["away_team_id"]] = str(row["away_name"])
        if pd.notna(row.get("home_elo")):
            id_to_elo[row["home_team_id"]] = float(row["home_elo"])
        if pd.notna(row.get("away_elo")):
            id_to_elo[row["away_team_id"]] = float(row["away_elo"])

    # Precompute 3 clean layouts (circle uses r=0.85 so perimeter labels have generous clearance)
    ordered_nodes = sorted(G.nodes(), key=lambda n: pr.get(n, 0.0), reverse=True)
    n_cnt = max(len(ordered_nodes), 1)
    circle_pos = {
        node: (
            0.85 * math.sin(2.0 * math.pi * idx / n_cnt),
            0.85 * math.cos(2.0 * math.pi * idx / n_cnt),
        )
        for idx, node in enumerate(ordered_nodes)
    }
    try:
        kk_pos = nx.kamada_kawai_layout(G.to_undirected()) if len(G) > 1 else circle_pos
    except Exception:
        kk_pos = circle_pos
    spring_pos = nx.spring_layout(G, seed=42, k=1.2) if len(G) > 1 else circle_pos

    edges = [
        {
            "u": id_to_name.get(u, str(u)),
            "v": id_to_name.get(v, str(v)),
            "u_id": u,
            "v_id": v,
            "weight": round(float(d.get("weight", 0.0)), 3),
        }
        for u, v, d in G.edges(data=True)
    ]

    nodes = []
    for rank_idx, n in enumerate(ordered_nodes, start=1):
        out_v = float(out_str.get(n, 0.0))
        in_v = float(in_str.get(n, 0.0))
        nodes.append(
            {
                "id": n,
                "name": id_to_name.get(n, str(n)),
                "pr_rank": rank_idx,
                "pagerank": round(float(pr.get(n, 0.0)), 5),
                "out_strength": round(out_v, 2),
                "in_strength": round(in_v, 2),
                "net_strength": round(out_v - in_v, 2),
                "betweenness": round(float(btw.get(n, 0.0)), 4),
                "elo": round(float(id_to_elo.get(n, 1650.0)), 1),
                "pos_circle": circle_pos[n],
                "pos_kk": (float(kk_pos[n][0]), float(kk_pos[n][1])),
                "pos_spring": (float(spring_pos[n][0]), float(spring_pos[n][1])),
            }
        )

    matches_in_window = int(((df["date_dt"] >= start_dt) & (df["date_dt"] < latest_dt)).sum())
    return {
        "window_days": window_days,
        "date_range": f"{start_dt.strftime('%y-%m-%d')} → {(latest_dt - pd.Timedelta(days=1)).strftime('%y-%m-%d')}",
        "matches_in_window": matches_in_window,
        "edges": edges,
        "nodes": nodes,
    }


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
    """Clean 100% horizontal stacked 1X2 bar chart — zero label collision, instant comparison."""
    keys = [k for k in MODEL_ORDER if k in all_models][::-1]  # Put AI Agent at top
    names = [MODEL_SHORT.get(k, k) for k in keys]

    h_vals = [all_models[k]["probabilities"]["home_win"] * 100.0 for k in keys]
    d_vals = [all_models[k]["probabilities"]["draw"] * 100.0 for k in keys]
    a_vals = [all_models[k]["probabilities"]["away_win"] * 100.0 for k in keys]

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"{home} (1)",
                y=names,
                x=h_vals,
                orientation="h",
                text=[f"{v:.1f}%" if v >= 8.5 else "" for v in h_vals],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate=f"<b>%{{y}}</b><br>{home} Win (1): %{{x:.1f}}%<extra></extra>",
                marker_color="#18181B",
            ),
            go.Bar(
                name="Draw (X)",
                y=names,
                x=d_vals,
                orientation="h",
                text=[f"{v:.1f}%" if v >= 8.5 else "" for v in d_vals],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate="<b>%{y}</b><br>Draw (X): %{x:.1f}%<extra></extra>",
                marker_color="#71717A",
            ),
            go.Bar(
                name=f"{away} (2)",
                y=names,
                x=a_vals,
                orientation="h",
                text=[f"{v:.1f}%" if v >= 8.5 else "" for v in a_vals],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate=f"<b>%{{y}}</b><br>{away} Win (2): %{{x:.1f}}%<extra></extra>",
                marker_color="#C8161D",
            ),
        ]
    )
    fig.update_layout(
        barmode="stack",
        title=f"1X2 probability split across predictors — {home} vs {away}",
        xaxis_title="Calibrated probability (%)",
        xaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False),
        yaxis=dict(showgrid=False),
        height=300,
        bargap=0.28,
        margin=dict(l=20, r=20, t=52, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _build_interactive_graph_figure(
    snapshot: dict[str, Any],
    home_team: str,
    away_team: str,
    layout_mode: str,
    focus_mode: str,
    size_metric: str,
    min_weight: float,
    show_all_labels: bool = False,
) -> tuple[go.Figure, pd.DataFrame, dict[str, Any]]:
    """Build a crisp, non-overlapping directed match graph with arrowheads and radial labels."""
    pos_key = {
        "Ranked circle": "pos_circle",
        "Kamada-Kawai": "pos_kk",
        "Spring": "pos_spring",
    }.get(layout_mode, "pos_circle")

    all_nodes = snapshot["nodes"]
    all_edges = snapshot["edges"]

    if focus_mode == "Top 10 by PageRank":
        keep_names = {n["name"] for n in all_nodes[:10]} | {home_team, away_team}
    elif focus_mode == "Matchup & direct links":
        neighbors = {home_team, away_team}
        for e in all_edges:
            if e["weight"] >= min_weight and (e["u"] in (home_team, away_team) or e["v"] in (home_team, away_team)):
                neighbors.add(e["u"])
                neighbors.add(e["v"])
        keep_names = neighbors
    else:
        keep_names = {n["name"] for n in all_nodes}

    nodes = [n for n in all_nodes if n["name"] in keep_names]
    pos_by_name = {n["name"]: n[pos_key] for n in nodes}

    bg_x: list[float | None] = []
    bg_y: list[float | None] = []
    home_x: list[float | None] = []
    home_y: list[float | None] = []
    away_x: list[float | None] = []
    away_y: list[float | None] = []
    arrow_annotations: list[dict[str, Any]] = []

    kept_edges = 0
    direct_h_to_a = 0.0
    direct_a_to_h = 0.0
    for e in all_edges:
        u, v, w = e["u"], e["v"], e["weight"]
        if u == home_team and v == away_team:
            direct_h_to_a += w
        elif u == away_team and v == home_team:
            direct_a_to_h += w

        if w < min_weight or u not in pos_by_name or v not in pos_by_name:
            continue
        kept_edges += 1
        x0, y0 = pos_by_name[u]
        x1, y1 = pos_by_name[v]
        if u == home_team:
            home_x.extend([x0, x1, None])
            home_y.extend([y0, y1, None])
            arrow_annotations.append(
                dict(
                    ax=x0, ay=y0, x=x0 + 0.82 * (x1 - x0), y=y0 + 0.82 * (y1 - y0),
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.6,
                    arrowcolor="rgba(24,24,27,0.72)", text="",
                )
            )
        elif u == away_team:
            away_x.extend([x0, x1, None])
            away_y.extend([y0, y1, None])
            arrow_annotations.append(
                dict(
                    ax=x0, ay=y0, x=x0 + 0.82 * (x1 - x0), y=y0 + 0.82 * (y1 - y0),
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.6,
                    arrowcolor="rgba(200,22,29,0.72)", text="",
                )
            )
        else:
            bg_x.extend([x0, x1, None])
            bg_y.extend([y0, y1, None])

    metric_col = {
        "PageRank": "pagerank",
        "Out-strength": "out_strength",
        "Net dominance": "net_strength",
    }.get(size_metric, "pagerank")
    raw_vals = np.array([float(n[metric_col]) for n in nodes], dtype=float)
    if len(raw_vals) and raw_vals.max() > raw_vals.min():
        norm_vals = (raw_vals - raw_vals.min()) / (raw_vals.max() - raw_vals.min())
    else:
        norm_vals = np.full(len(nodes), 0.5)
    node_sizes = [18.0 + float(nv) * 30.0 for nv in norm_vals]

    node_colors = []
    for n in nodes:
        if n["name"] == home_team:
            node_colors.append("#18181B")
        elif n["name"] == away_team:
            node_colors.append("#C8161D")
        elif n["pr_rank"] <= 4:
            node_colors.append("#2563EB")
        else:
            node_colors.append("#78716C")

    node_hover = [
        (
            f"<b>#{n['pr_rank']} {n['name']}</b><br>"
            f"PageRank: {n['pagerank']:.5f}<br>"
            f"Latest Elo: {n['elo']:.1f}<br>"
            f"Out-strength (wins): {n['out_strength']:.1f}<br>"
            f"In-strength (losses): {n['in_strength']:.1f}<br>"
            f"Net dominance: {n['net_strength']:+.1f}"
        )
        for n in nodes
    ]

    # Radial outer labels on Ranked Circle with angle-aware anchoring (0% overlap); selective elsewhere
    if layout_mode == "Ranked circle":
        label_x = []
        label_y = []
        label_pos = []
        for n in nodes:
            px, py = n[pos_key]
            ang = math.atan2(py, px)
            lx = 1.03 * math.cos(ang)
            ly = 1.03 * math.sin(ang)
            label_x.append(lx)
            label_y.append(ly)
            if abs(math.cos(ang)) < 0.28:
                label_pos.append("top center" if py >= 0 else "bottom center")
            elif math.cos(ang) >= 0:
                label_pos.append("middle right")
            else:
                label_pos.append("middle left")
        label_texts = [f"#{n['pr_rank']} {n['name']}" for n in nodes]
        node_mode = "markers"
        extra_label_trace = go.Scatter(
            x=label_x,
            y=label_y,
            mode="text",
            text=label_texts,
            textposition=label_pos,
            textfont=dict(size=10.5, color="#1C1917"),
            hoverinfo="none",
            showlegend=False,
        )
    else:
        label_texts = [
            f"#{n['pr_rank']} {n['name']}"
            if (show_all_labels or n["pr_rank"] <= 6 or n["name"] in (home_team, away_team))
            else ""
            for n in nodes
        ]
        node_mode = "markers+text"
        extra_label_trace = None

    traces = [
        go.Scatter(
            x=bg_x,
            y=bg_y,
            mode="lines",
            name="Other rivalries",
            line=dict(width=0.7, color="rgba(120,113,108,0.18)"),
            hoverinfo="none",
        ),
        go.Scatter(
            x=home_x,
            y=home_y,
            mode="lines",
            name=f"{home_team} → defeated rivals",
            line=dict(width=2.0, color="rgba(24,24,27,0.68)"),
            hoverinfo="none",
        ),
        go.Scatter(
            x=away_x,
            y=away_y,
            mode="lines",
            name=f"{away_team} → defeated rivals",
            line=dict(width=2.0, color="rgba(200,22,29,0.68)"),
            hoverinfo="none",
        ),
        go.Scatter(
            x=[n[pos_key][0] for n in nodes],
            y=[n[pos_key][1] for n in nodes],
            mode=node_mode,
            name="Clubs",
            text=label_texts if node_mode == "markers+text" else None,
            textposition="top center",
            textfont=dict(size=10.5),
            hovertext=node_hover,
            hoverinfo="text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=1.8, color="#FFFFFF"),
            ),
        ),
    ]
    if extra_label_trace is not None:
        traces.append(extra_label_trace)

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=(
            f"Directed match dominance ({snapshot['window_days']}d · {layout_mode}) — "
            f"Black: {home_team} · Red: {away_team} · Blue: Top-4"
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.03, xanchor="center", x=0.5),
        height=600,
        annotations=arrow_annotations[:36],
        xaxis=dict(visible=False, range=[-1.75, 1.75] if layout_mode == "Ranked circle" else None),
        yaxis=dict(visible=False, range=[-1.28, 1.28] if layout_mode == "Ranked circle" else None),
        margin=dict(l=10, r=10, t=46, b=42),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    ranking_df = pd.DataFrame(
        [
            {
                "Rank": n["pr_rank"],
                "Club": n["name"],
                "PageRank": n["pagerank"],
                "Elo": n["elo"],
                "Out-str": n["out_strength"],
                "Net dom": n["net_strength"],
            }
            for n in nodes
        ]
    )

    summary = {
        "nodes_shown": len(nodes),
        "edges_shown": kept_edges,
        "direct_h_to_a": round(direct_h_to_a, 2),
        "direct_a_to_h": round(direct_a_to_h, 2),
    }
    return fig, ranking_df, summary


def _pagerank_vs_elo_chart(
    snapshot: dict[str, Any],
    home_team: str,
    away_team: str,
    show_all_labels: bool = False,
) -> go.Figure:
    """Scatter plot contrasting NetworkX PageRank against Elo with non-overlapping labels."""
    df_n = pd.DataFrame(snapshot["nodes"])
    colors = [
        "#18181B" if r == home_team else ("#C8161D" if r == away_team else "#57534E")
        for r in df_n["name"]
    ]
    sizes = [18 if r in (home_team, away_team) else 11 for r in df_n["name"]]

    fig = go.Figure()
    x_vals = df_n["elo"].to_numpy(dtype=float)
    y_vals = df_n["pagerank"].to_numpy(dtype=float)
    highlight_set = {home_team, away_team} | set(df_n.head(4)["name"])

    if len(df_n) >= 3:
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        residuals = np.abs(y_vals - (slope * x_vals + intercept))
        top_res_idx = np.argsort(residuals)[-3:]
        for idx_r in top_res_idx:
            highlight_set.add(str(df_n.iloc[int(idx_r)]["name"]))
        xs = np.linspace(x_vals.min() - 20, x_vals.max() + 20, 40)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=slope * xs + intercept,
                mode="lines",
                name="Expected PageRank for Elo",
                line=dict(dash="dash", color="#A8A29E", width=1.6),
                hoverinfo="none",
            )
        )

    labels = [
        r if (show_all_labels or r in highlight_set) else ""
        for r in df_n["name"]
    ]
    fig.add_trace(
        go.Scatter(
            x=df_n["elo"],
            y=df_n["pagerank"],
            mode="markers+text",
            text=labels,
            textposition="top center",
            textfont=dict(size=10.5),
            name="Premier League clubs",
            customdata=df_n[["name", "pr_rank", "net_strength"]],
            hovertemplate=(
                "<b>#%{customdata[1]} %{customdata[0]}</b><br>"
                "Elo: %{x:.1f}<br>"
                "PageRank: %{y:.5f}<br>"
                "Net dominance: %{customdata[2]:+.1f}<extra></extra>"
            ),
            marker=dict(size=sizes, color=colors, line=dict(width=1.5, color="#FFFFFF")),
        )
    )
    x_pad = max((x_vals.max() - x_vals.min()) * 0.12, 25.0)
    y_pad = max((y_vals.max() - y_vals.min()) * 0.15, 0.005)
    fig.update_layout(
        title="Network efficiency: PageRank vs Elo (above dashed line = giant-killers beating top rivals)",
        xaxis_title="Latest Elo rating",
        yaxis_title="NetworkX PageRank (weighted)",
        xaxis=dict(range=[x_vals.min() - x_pad, x_vals.max() + x_pad], gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(range=[max(0.0, y_vals.min() - y_pad), y_vals.max() + y_pad], gridcolor="rgba(0,0,0,0.06)"),
        height=420,
        margin=dict(l=20, r=20, t=48, b=20),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _live_attack_defense_quadrant(
    standings_df: pd.DataFrame,
    home_team: str,
    away_team: str,
    show_all_labels: bool = False,
) -> go.Figure:
    """Dynamic Attack (GF) vs Defense (GA inverted) tactical quadrant with clear zones."""
    avg_gf = float(standings_df["gf"].mean())
    avg_ga = float(standings_df["ga"].mean())
    min_ga, max_ga = float(standings_df["ga"].min()), float(standings_df["ga"].max())
    min_gf, max_gf = float(standings_df["gf"].min()), float(standings_df["gf"].max())
    ga_pad = max((max_ga - min_ga) * 0.18, 2.5)
    gf_pad = max((max_gf - min_gf) * 0.25, 3.8)

    def _is_match_team(t_name: str, target: str) -> bool:
        tok = target.lower().split()[0]
        return tok in t_name.lower()

    def _zone_color(row: pd.Series) -> str:
        t = str(row["team"])
        if _is_match_team(t, home_team):
            return "#18181B"
        if _is_match_team(t, away_team):
            return "#C8161D"
        rk = int(row["rank"])
        if rk <= 4:
            return "#16A34A"
        if rk >= 18:
            return "#DC2626"
        return "#64748B"

    colors = [_zone_color(r) for _, r in standings_df.iterrows()]
    sizes = [13 + float(r["points"]) * 0.62 for _, r in standings_df.iterrows()]
    labels = [
        str(r["team"])
        if (
            show_all_labels
            or int(r["rank"]) <= 5
            or int(r["rank"]) >= 18
            or _is_match_team(str(r["team"]), home_team)
            or _is_match_team(str(r["team"]), away_team)
        )
        else ""
        for _, r in standings_df.iterrows()
    ]

    fig = go.Figure()
    # Subtle quadrant tints (remember GA axis is reversed: smaller GA is on the right)
    fig.add_shape(
        type="rect",
        x0=avg_ga, x1=min_ga - ga_pad, y0=avg_gf, y1=max_gf + gf_pad,
        fillcolor="rgba(22,163,74,0.06)", line_width=0, layer="below",
    )
    fig.add_shape(
        type="rect",
        x0=max_ga + ga_pad, x1=avg_ga, y0=min_gf - gf_pad, y1=avg_gf,
        fillcolor="rgba(220,38,38,0.06)", line_width=0, layer="below",
    )
    fig.add_vline(
        x=avg_ga, line_dash="dot", line_color="#A8A29E",
        annotation_text=f"Avg GA ({avg_ga:.1f})", annotation_position="bottom right",
    )
    fig.add_hline(
        y=avg_gf, line_dash="dot", line_color="#A8A29E",
        annotation_text=f"Avg GF ({avg_gf:.1f})", annotation_position="top left",
    )

    # Quadrant corner annotations cleanly tucked at outer boundary
    for qx, qy, qtxt, qcol in [
        (min_ga - ga_pad * 0.62, max_gf + gf_pad * 0.84, "ELITE (High GF · Low GA)", "#15803D"),
        (max_ga + ga_pad * 0.62, max_gf + gf_pad * 0.84, "HIGH-TEMPO ATTACK", "#57534E"),
        (min_ga - ga_pad * 0.62, min_gf - gf_pad * 0.78, "PRAGMATIC / LOW-BLOCK", "#57534E"),
        (max_ga + ga_pad * 0.62, min_gf - gf_pad * 0.78, "DANGER ZONE", "#B91C1C"),
    ]:
        fig.add_annotation(
            x=qx, y=qy, text=f"<b>{qtxt}</b>", showarrow=False,
            font=dict(size=10.5, color=qcol),
        )

    fig.add_trace(
        go.Scatter(
            x=standings_df["ga"],
            y=standings_df["gf"],
            mode="markers+text",
            text=labels,
            textposition="top center",
            textfont=dict(size=10.5),
            customdata=standings_df[["team", "rank", "points", "record", "gd", "ppg"]],
            hovertemplate=(
                "<b>#%{customdata[1]} %{customdata[0]}</b><br>"
                "Points: %{customdata[2]} (%{customdata[5]:.2f} PPG)<br>"
                "Record: %{customdata[3]} · GD: %{customdata[4]}<br>"
                "GF: %{y} · GA: %{x}<extra></extra>"
            ),
            marker=dict(size=sizes, color=colors, line=dict(width=1.5, color="#FFFFFF")),
        )
    )
    fig.update_layout(
        title="Live Premier League tactical map — Attack (GF) vs Defense (GA reversed: right = tighter defense)",
        xaxis_title="Goals conceded (GA) — fewer on the right →",
        yaxis_title="Goals scored (GF) — higher attack ↑",
        xaxis=dict(range=[max_ga + ga_pad, max(0.0, min_ga - ga_pad)], gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(range=[max(0.0, min_gf - gf_pad), max_gf + gf_pad], gridcolor="rgba(0,0,0,0.06)"),
        height=460,
        margin=dict(l=20, r=20, t=48, b=20),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _leaderboard_rps_chart(
    standings_df: pd.DataFrame, title: str = "Head-to-head mean RPS (lower is better)"
) -> go.Figure:
    """Horizontal zoomed RPS bar chart with Uniform Random & Market reference lines."""
    df_s = standings_df.sort_values("mean_rps", ascending=False).reset_index(drop=True)
    colors = [
        "#C8161D" if "agent" in str(p).lower() else ("#18181B" if "ensemble" in str(p).lower() else "#78716C")
        for p in df_s["predictor"]
    ]
    min_rps = float(df_s["mean_rps"].min())
    max_rps = max(float(df_s["mean_rps"].max()), 0.2222)

    fig = go.Figure(
        go.Bar(
            y=df_s["predictor"],
            x=df_s["mean_rps"],
            orientation="h",
            text=[f"{v:.5f}" for v in df_s["mean_rps"]],
            textposition="outside",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Mean RPS: %{x:.5f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.22222, line_dash="dot", line_color="#A8A29E",
        annotation_text="Random (0.222)", annotation_position="top left",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Mean Ranked Probability Score (lower = sharper calibration)",
        xaxis=dict(range=[max(0.0, min_rps - 0.018), max_rps + 0.012], gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(showgrid=False),
        height=340,
        bargap=0.32,
        margin=dict(l=20, r=40, t=48, b=25),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _cumulative_rps_chart(audit_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    max_len = 0
    for predictor, grp in audit_df.groupby("predictor"):
        g = grp.sort_values(["match_date", "match_id"]).reset_index(drop=True)
        max_len = max(max_len, len(g))
        cum_rps = g["rps"].expanding().mean()
        p_str = str(predictor)
        is_agent = "agent" in p_str.lower()
        is_mkt = "market" in p_str.lower()
        color = "#C8161D" if is_agent else ("#18181B" if is_mkt else None)
        width = 3.2 if is_agent else (2.4 if is_mkt else 1.5)
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(g) + 1)),
                y=cum_rps,
                mode="lines+markers" if len(g) <= 25 else "lines",
                name=p_str,
                line=dict(width=width, color=color) if color else dict(width=width),
            )
        )
    for milestone in (12, 50):
        if max_len > milestone:
            fig.add_vline(
                x=milestone, line_dash="dot", line_color="#A8A29E",
                annotation_text=f"N={milestone}", annotation_position="top right",
            )
    fig.update_layout(
        title="Cumulative mean RPS trajectory across settled matches (lower is better)",
        xaxis_title="Match # (chronological)",
        yaxis_title="Running mean RPS",
        xaxis=dict(gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0.06)"),
        height=395,
        margin=dict(l=20, r=20, t=44, b=96),
        legend=dict(orientation="h", yanchor="top", y=-0.30, xanchor="center", x=0.5),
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
st.session_state.setdefault(
    "agent_messages",
    [
        {
            "role": "assistant",
            "content": (
                "Welcome to **YFoot AI Agent Studio**. Ask me to analyze any Premier League fixture "
                "(for example, *\"Analyze Arsenal vs Chelsea\"* or *\"Predict Man City vs Liverpool\"*), "
                "or ask *\"Who leads the 100-match Arena leaderboard?\"*."
            ),
        }
    ],
)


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


def _load_fixture_and_jump_cb(home: str, away: str) -> None:
    st.session_state["pred_home"] = home
    st.session_state["pred_away"] = away
    st.session_state["pred_auto_run"] = True
    st.session_state["active_view"] = "Match predictor"


def _clear_context_cb() -> None:
    st.session_state["pred_context"] = ""


def _refresh_live_caches_cb() -> None:
    _get_live_fixtures_cached.clear()
    _get_live_standings_cached.clear()
    _get_live_news_cached.clear()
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
        "Medallion DuckDB ETL · Interactive temporal graph analytics · "
        "Calibrated walk-forward ML · FastMCP 3.x & live PL pulse"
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
            "Run prediction (ML + AI Agent)"
            if not is_stale or st.session_state["pred_result"] is None
            else "Update prediction",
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
            st.toast(
                f"Logged all 5 predictors for {home_team} vs {away_team} to Eval Ledger.",
                icon=":material/check_circle:",
            )
            st.rerun()

        analysis = st.session_state["pred_result"]
        if analysis is not None:
            pred = analysis["prediction"]
            r_home = pred["home_team"]
            r_away = pred["away_team"]
            all_models = analysis["all_models"]
            feats = pred["features_used"]
            live_intel = analysis["live_intel"]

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
                    st.markdown("#### AI Agent synthesis & live tale of the tape")
                    st.markdown(analysis["analyst_brief"])
                    st.caption(
                        f"Backend: `{analysis['synthesis_backend']}` · "
                        f"ConfidenceAnchor clamped: `{analysis['guardrails']['guardrail_triggered']}`"
                    )

                    stds = live_intel.get("live_standings") or {}
                    h_std, a_std = stds.get("home"), stds.get("away")
                    if h_std and a_std:
                        t1, t2, t3 = st.columns(3)
                        t1.metric(
                            "Live PL rank",
                            f"#{h_std['rank']} vs #{a_std['rank']}",
                            f"{a_std['rank'] - h_std['rank']:+d} edge",
                            border=True,
                        )
                        t2.metric(
                            "Live points",
                            f"{h_std['points']} vs {a_std['points']}",
                            f"{h_std['points'] - a_std['points']:+d} pts",
                            border=True,
                        )
                        t3.metric(
                            "Goal diff (GD)",
                            f"{h_std['gd']} vs {a_std['gd']}",
                            f"{h_std.get('gd_num', 0) - a_std.get('gd_num', 0):+d}",
                            border=True,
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
#  VIEW 2: LIVE PL PULSE (DYNAMIC REAL-TIME TABLE, TACTICAL QUADRANT & NEWS)
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "Live PL pulse":
    h_cur = st.session_state["pred_home"]
    a_cur = st.session_state["pred_away"]

    st.subheader("Live Premier League pulse — real-time standings, tactical map & news stream")
    st.caption(
        "Live season data fetched dynamically via ESPN Premier League public API & Google News RSS "
        "(zero API keys required) to contextualize pre-match predictions."
    )

    std_payload = _get_live_standings_cached()
    sb_payload = _get_live_fixtures_cached()
    news_payload = _get_live_news_cached(14)

    standings_rows = std_payload.get("standings") or []
    if standings_rows:
        df_std = pd.DataFrame(standings_rows)
        leader = df_std.iloc[0]
        second = df_std.iloc[1] if len(df_std) > 1 else leader
        fourth = df_std.iloc[3] if len(df_std) > 3 else leader
        eighteenth = df_std.iloc[17] if len(df_std) > 17 else df_std.iloc[-1]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "League leader",
            str(leader["team"]),
            f"{leader['points']} pts ({leader['ppg']:.2f} PPG)",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m2.metric(
            "Title gap (#1 vs #2)",
            f"+{int(leader['points']) - int(second['points'])} pts",
            f"Over {second['team']}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m3.metric(
            "Top-4 UCL cutoff",
            f"{fourth['points']} pts",
            f"#4 {fourth['team']}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m4.metric(
            "Relegation line (#18)",
            f"{eighteenth['points']} pts",
            f"{eighteenth['team']}",
            delta_color="off",
            border=True,
            height="stretch",
        )

        # Attack vs Defense Tactical Map
        with st.container(border=True):
            show_all_live = st.toggle(
                "Show all 20 club labels",
                value=False,
                key="live_show_all_labels",
                help="By default shows Top 5, Bottom 3 & selected matchup to keep labels clean; hover any bubble for full stats.",
            )
            st.plotly_chart(
                _live_attack_defense_quadrant(df_std, h_cur, a_cur, show_all_labels=show_all_live),
                width="stretch",
                key="live_attack_defense_chart",
                alt="Scatter plot of live Premier League goals scored versus goals conceded",
            )
            st.caption(
                "**Reading the tactical map:** Top-right = **Elite** (high scoring + tight defense). "
                "Top-left = **High-tempo entertainers**. Bottom-right = **Pragmatic/low-block**. "
                f"Bubble size = Points · Black = {h_cur} · Red = {a_cur} · Green = Top-4 · Crimson = Bottom-3."
            )

        left_tbl, right_feed = st.columns([1.35, 1.0], gap="medium")
        with left_tbl:
            with st.container(border=True):
                st.markdown("#### Live standings table")
                zone = st.segmented_control(
                    "Filter table zone",
                    options=["All 20", "Top 6", "Mid-table (7–14)", "Relegation (15–20)"],
                    default="All 20",
                    key="live_zone_filter",
                    label_visibility="collapsed",
                ) or "All 20"

                if zone == "Top 6":
                    view_df = df_std[df_std["rank"] <= 6]
                elif zone == "Mid-table (7–14)":
                    view_df = df_std[(df_std["rank"] >= 7) & (df_std["rank"] <= 14)]
                elif zone == "Relegation (15–20)":
                    view_df = df_std[df_std["rank"] >= 15]
                else:
                    view_df = df_std

                max_pts = max(int(df_std["points"].max()), 1)
                st.dataframe(
                    view_df[["rank", "team", "played", "record", "gf", "ga", "gd", "points", "ppg"]],
                    hide_index=True,
                    width="stretch",
                    height=440,
                    column_config={
                        "rank": st.column_config.NumberColumn("#", width="small"),
                        "team": st.column_config.TextColumn("Club"),
                        "played": st.column_config.NumberColumn("MP", width="small"),
                        "record": st.column_config.TextColumn("W-D-L", width="small"),
                        "gf": st.column_config.NumberColumn("GF", width="small"),
                        "ga": st.column_config.NumberColumn("GA", width="small"),
                        "gd": st.column_config.TextColumn("GD", width="small"),
                        "points": st.column_config.ProgressColumn(
                            "Pts", min_value=0, max_value=max_pts, format="%d"
                        ),
                        "ppg": st.column_config.ProgressColumn(
                            "PPG", min_value=0.0, max_value=3.0, format="%.2f"
                        ),
                    },
                    alt="Live Premier League standings table with points and PPG progress bars",
                )

        with right_feed:
            with st.container(border=True):
                st.markdown("#### Upcoming fixtures (1-click predict)")
                pl_live = [f for f in sb_payload.get("fixtures", []) if f.get("in_warehouse")]
                if pl_live:
                    for idx_f, fx in enumerate(pl_live[:5]):
                        c_fx, c_go = st.columns([2.2, 1.0], vertical_alignment="center")
                        c_fx.markdown(
                            f"**{fx['home_team']} vs {fx['away_team']}**  \n"
                            f":gray[{fx['date']} · {fx['status'].replace('STATUS_', '').title()}]"
                        )
                        c_go.button(
                            "Predict",
                            icon=":material/arrow_forward:",
                            on_click=_load_fixture_and_jump_cb,
                            args=(fx["home_team"], fx["away_team"]),
                            width="stretch",
                            key=f"jump_live_fx_{idx_f}",
                        )
                else:
                    st.caption("No warehouse-matched Premier League fixtures scheduled on today's scoreboard.")

            with st.container(border=True):
                st.markdown("#### Live news & injury pulse")
                news_filter = st.segmented_control(
                    "Filter news",
                    options=["All headlines", "Injury / doubt alerts", "Selected matchup"],
                    default="All headlines",
                    key="live_news_filter",
                    label_visibility="collapsed",
                ) or "All headlines"

                articles = news_payload.get("articles") or []
                if news_filter == "Injury / doubt alerts":
                    articles = [a for a in articles if a.get("injury_signals", 0) > 0]
                elif news_filter == "Selected matchup":
                    toks = [h_cur.lower().split()[0], a_cur.lower().split()[0]]
                    articles = [
                        a
                        for a in articles
                        if any(tok in f"{a.get('title', '')} {a.get('summary', '')}".lower() for tok in toks)
                    ]

                if articles:
                    for art in articles[:8]:
                        inj_n = art.get("injury_signals", 0)
                        badge_txt = f" :orange-badge[{inj_n} injury signal]" if inj_n > 0 else ""
                        st.markdown(
                            f"- **[{art.get('origin', 'Web')} · {art.get('published', '')}]** "
                            f"{art.get('title', '')}{badge_txt}"
                        )
                else:
                    st.caption("No headlines match this filter right now.")
    else:
        st.info(
            "Live ESPN Premier League standings are currently unreachable (offline mode). "
            "Historical warehouse analytics & Match Predictor remain fully operational.",
            title="Offline fallback",
        )


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 3: INTERACTIVE TEMPORAL GRAPH EXPLORER
# ──────────────────────────────────────────────────────────────────────────────

elif active_view == "Temporal graph":
    h_cur = st.session_state["pred_home"]
    a_cur = st.session_state["pred_away"]

    st.subheader("Interactive temporal match graph explorer")
    st.caption(
        "Explore how Premier League dominance propagates through a time-decayed directed NetworkX graph "
        "(strictly built on matches before kickoff to prevent future data leakage)."
    )

    with st.container(border=True):
        g_ctrl1, g_ctrl2, g_ctrl3 = st.columns([1.2, 1.3, 1.5], vertical_alignment="bottom")
        window_days = g_ctrl1.segmented_control(
            "Lookback window",
            options=[90, 180, 365, 730],
            default=365,
            format_func=lambda d: f"{d}d",
            key="graph_window_days",
        ) or 365
        layout_mode = g_ctrl2.segmented_control(
            "Graph layout",
            options=["Ranked circle", "Kamada-Kawai", "Spring"],
            default="Ranked circle",
            key="graph_layout_mode",
        ) or "Ranked circle"
        focus_mode = g_ctrl3.segmented_control(
            "Club focus",
            options=["All clubs", "Matchup & direct links", "Top 10 by PageRank"],
            default="All clubs",
            key="graph_focus_mode",
        ) or "All clubs"

        g_ctrl4, g_ctrl5, g_ctrl6 = st.columns([1.4, 1.8, 0.9], vertical_alignment="bottom")
        size_metric = g_ctrl4.segmented_control(
            "Node size metric",
            options=["PageRank", "Out-strength", "Net dominance"],
            default="PageRank",
            key="graph_size_metric",
        ) or "PageRank"
        min_weight = g_ctrl5.slider(
            "Minimum edge dominance weight (filter weak ties)",
            min_value=0.0,
            max_value=4.0,
            value=0.8,
            step=0.2,
            key="graph_min_weight",
        )
        show_all_graph_labels = g_ctrl6.toggle(
            "All labels",
            value=False,
            key="graph_show_all_labels",
            help="Show all labels in Kamada-Kawai/Spring (Ranked circle always shows all 20 cleanly around the perimeter).",
        )

    snapshot = _load_graph_snapshot(str(yfoot_srv.DB_PATH), window_days=int(window_days))
    g_fig, pr_table, g_summary = _build_interactive_graph_figure(
        snapshot,
        home_team=h_cur,
        away_team=a_cur,
        layout_mode=layout_mode,
        focus_mode=focus_mode,
        size_metric=size_metric,
        min_weight=float(min_weight),
        show_all_labels=bool(show_all_graph_labels),
    )

    # Top Graph KPIs
    gk1, gk2, gk3, gk4 = st.columns(4)
    gk1.metric("Window span", snapshot["date_range"], f"{snapshot['matches_in_window']} matches", delta_color="off", border=True, height="stretch")
    gk2.metric("Active graph", f"{g_summary['nodes_shown']} clubs", f"{g_summary['edges_shown']} strong links", delta_color="off", border=True, height="stretch")
    gk3.metric(
        f"{h_cur} → {a_cur} edge",
        f"{g_summary['direct_h_to_a']:.2f}",
        "Home dominance weight",
        delta_color="off",
        border=True,
        height="stretch",
    )
    gk4.metric(
        f"{a_cur} → {h_cur} edge",
        f"{g_summary['direct_a_to_h']:.2f}",
        "Away dominance weight",
        delta_color="off",
        border=True,
        height="stretch",
    )

    g_left, g_right = st.columns([1.75, 1.0], gap="medium")
    with g_left:
        with st.container(border=True):
            st.plotly_chart(
                g_fig,
                width="stretch",
                key="temporal_graph_chart",
                alt="Interactive directed NetworkX Premier League temporal match graph",
            )
    with g_right:
        with st.container(border=True):
            st.markdown(f"#### {window_days}-day network rankings")
            st.dataframe(
                pr_table,
                hide_index=True,
                width="stretch",
                height=520,
                column_config={
                    "Rank": st.column_config.NumberColumn("#", width="small"),
                    "PageRank": st.column_config.ProgressColumn(
                        "PageRank",
                        min_value=0.0,
                        max_value=float(pr_table["PageRank"].max()) * 1.05 if not pr_table.empty else 0.1,
                        format="%.4f",
                    ),
                    "Elo": st.column_config.NumberColumn("Elo", format="%.0f"),
                    "Out-str": st.column_config.NumberColumn("Out", format="%.1f"),
                    "Net dom": st.column_config.NumberColumn("Net", format="%+.1f"),
                },
                alt="Premier League NetworkX PageRank and dominance rankings",
            )

    # Second chart: PageRank vs Elo Overperformance Scatter
    with st.container(border=True):
        st.plotly_chart(
            _pagerank_vs_elo_chart(
                snapshot, h_cur, a_cur, show_all_labels=bool(show_all_graph_labels)
            ),
            width="stretch",
            key="graph_pr_vs_elo_chart",
            alt="Scatter plot of NetworkX PageRank versus Elo rating across Premier League clubs",
        )

    # Clear mainstream pedagogical explanations
    with st.container(border=True):
        st.markdown("#### How to read the temporal match graph (plain-English guide)")
        e1, e2, e3 = st.columns(3, gap="medium")
        with e1:
            st.markdown(
                "**1. Directed weighted edges (`Winner → Loser`)**  \n"
                "Every Premier League result adds a directed link from winner to loser weighted by "
                "`(1 + goal difference) × exp(-0.5 × age/365)`. Recent emphatic wins shine brightly; "
                "old matches fade smoothly."
            )
        with e2:
            st.markdown(
                "**2. Why PageRank beats raw wins**  \n"
                "Originally built by Google to rank web pages, **PageRank** rewards beating *strong* rivals. "
                "Defeating #1 transfers far more prestige than beating #20 — capturing schedule strength "
                "and indirect comparison chains (`A beat B who beat C`)."
            )
        with e3:
            st.markdown(
                "**3. Zero-leakage discipline**  \n"
                "For every historical match trained or evaluated in YFoot Lite, the graph is reconstructed "
                "strictly on matches with `date < match_date`. Compare `90d` (hot momentum) vs `730d` "
                "(structural hierarchy) above."
            )


# ──────────────────────────────────────────────────────────────────────────────
#  VIEW 4: AI AGENT STUDIO (CONVERSATIONAL MCP TRACE)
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
#  VIEW 5: ARENA LEADERBOARD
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
        k1, k2, k3, k4 = st.columns([1.65, 0.9, 0.85, 0.85])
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
#  VIEW 6: COHORT INSIGHTS (12 vs 50 vs 100 MATCHES)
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
#  VIEW 7: COUNTERFACTUAL WHAT-IF LAB (`@st.fragment`)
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
#  VIEW 8: TEMPORAL CV PROOF & EVAL LEDGER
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
