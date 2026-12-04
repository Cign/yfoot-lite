"""
app/dashboard_live_v2.py
========================
YFoot Lite // Live Agent v2 — Interactive Streamlit Showcase Dashboard.

Connected directly to the FastMCP 3.x server (`mcp_server/server.py`) via
in-process `fastmcp.Client` (or Streamable HTTP when `YFOOT_MCP_URL` is set).

Tabs:
  1. Match Predictor (ML vs Agent) — Team picker, Live PL fixtures, Live Intel, 5-model comparator
  2. AI Agent Studio (Chat + Live MCP Tool Trace + Guardrails)
  3. Arena Leaderboard (Harness LLM MCP Agent vs Calibrated ML vs Market)
  4. Cohort Insights (12 vs 50 vs 100 Matches — Convergence & Takeaways)
  5. Counterfactual What-If Lab (`@st.fragment`)
  6. Temporal Graph Explorer (NetworkX Premier League Snapshot + PageRank Table)
  7. Temporal CV Proof & Eval Ledger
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

MODEL_LABELS = {
    "ai_agent_guarded": "AI Agent (Live Intel + Guardrails)",
    "ml_ensemble_calibrated": "Graph-7 Ensemble (Calibrated)",
    "ml_lgbm_calibrated": "LightGBM (Calibrated)",
    "ml_logreg": "Logistic Regression",
    "market_devigged": "Elo / Market Prior",
}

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
        height=320,
        margin=dict(l=20, r=20, t=36 if title else 24, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _multi_model_comparison_chart(
    all_models: dict[str, dict[str, Any]], home: str, away: str
) -> go.Figure:
    order = [
        "ai_agent_guarded",
        "ml_ensemble_calibrated",
        "ml_lgbm_calibrated",
        "ml_logreg",
        "market_devigged",
    ]
    names = [MODEL_LABELS.get(k, k) for k in order if k in all_models]
    keys = [k for k in order if k in all_models]

    fig = go.Figure(
        data=[
            go.Bar(
                name=f"{home} Win (1)",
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
                name=f"{away} Win (2)",
                x=names,
                y=[all_models[k]["probabilities"]["away_win"] * 100 for k in keys],
                text=[f"{all_models[k]['probabilities']['away_win']*100:.1f}%" for k in keys],
                textposition="outside",
                marker_color="#D71921",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=f"1X2 Probability Comparison Across All Predictors: {home} vs {away}",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=370,
        margin=dict(l=20, r=20, t=44, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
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


def _leaderboard_rps_chart(standings_df: pd.DataFrame, title: str = "Head-to-Head Mean RPS (Lower is Better ↓)") -> go.Figure:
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
        title="Cumulative Mean RPS Trajectory Across Settled Matches (Lower is Better ↓)",
        xaxis_title="Match # (Chronological)",
        yaxis_title="Running Mean RPS",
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


# ──────────────────────────────────────────────────────────────────────────────
#  HEADER & WAREHOUSE CHECK
# ──────────────────────────────────────────────────────────────────────────────

st.title("YFoot Lite // Live Agent v2")
st.caption(
    "Medallion DuckDB ETL · Conservative Temporal Graph Features · "
    "Calibrated Walk-Forward ML · FastMCP 3.x + Live Intel & Harness Arena"
)

if not yfoot_srv.DB_PATH.exists() or not yfoot_srv.BUNDLE_PATH.exists():
    st.warning(
        "Warehouse or trained model bundle not found. Run `make setup` "
        "(`python -m etl.pipeline && python -m ml.modeling_v2`) first."
    )
    st.stop()

teams_info = _call_mcp("yfoot_list_teams")
teams = teams_info["teams"]

if "sel_home" not in st.session_state:
    st.session_state["sel_home"] = "Arsenal" if "Arsenal" in teams else teams[0]
if "sel_away" not in st.session_state:
    st.session_state["sel_away"] = "Chelsea" if "Chelsea" in teams else (teams[1] if len(teams) > 1 else teams[0])

with st.sidebar:
    st.header("Pipeline Status")
    st.metric("Warehouse Matches", f"{teams_info['warehouse_matches']:,}")
    st.metric("Canonical Teams", f"{teams_info['count']}")
    st.caption("MCP Transport: `FastMCP in-process` (or `YFOOT_MCP_URL`)")
    st.divider()
    st.markdown(
        "**Live Data Sources (Zero-Key):**\n"
        "- Google News RSS (Injuries/Lineups)\n"
        "- ESPN PL Standings & Scoreboard\n"
        "- Optional Tavily / Gemini via `.env`"
    )

board = _call_mcp("yfoot_leaderboard")

(
    tab_predictor,
    tab_studio,
    tab_arena,
    tab_cohorts,
    tab_whatif,
    tab_graph,
    tab_proof,
) = st.tabs(
    [
        "Match Predictor (ML vs Agent)",
        "AI Agent Studio",
        "Arena Leaderboard",
        "Cohort Insights (12/50/100)",
        "What-If Lab",
        "Temporal Graph Explorer",
        "Temporal CV & Ledger",
    ]
)

# ──────────────────────────────────────────────────────────────────────────────
#  TAB 1: MATCH PREDICTOR & MULTI-MODEL COMPARATOR
# ──────────────────────────────────────────────────────────────────────────────
with tab_predictor:
    st.subheader("Interactive Match Predictor — Compare ML Models, Market & Live AI Agent")

    # Optional quick-load of live upcoming PL fixtures from ESPN
    live_sb = _call_mcp("yfoot_live_fixtures")
    pl_live = [f for f in live_sb.get("fixtures", []) if f.get("in_warehouse")]
    if pl_live:
        fixture_labels = ["Custom Matchup (pick teams below)"] + [
            f"{f['date']} · {f['home_team']} vs {f['away_team']} ({f['status'].replace('STATUS_', '')})"
            for f in pl_live
        ]
        chosen_live = st.selectbox(
            "Quick-Load Live Premier League Matchday Fixture (ESPN Live)",
            fixture_labels,
            index=0,
            key="live_fixture_picker",
        )
        if chosen_live != fixture_labels[0]:
            idx_live = fixture_labels.index(chosen_live) - 1
            st.session_state["sel_home"] = pl_live[idx_live]["home_team"]
            st.session_state["sel_away"] = pl_live[idx_live]["away_team"]

    c_sel1, c_sel2, c_sel3 = st.columns([1.2, 1.2, 1.0])
    home_team = c_sel1.selectbox(
        "Home Team",
        teams,
        index=teams.index(st.session_state["sel_home"]) if st.session_state["sel_home"] in teams else 0,
        key="main_home_select",
    )
    away_team = c_sel2.selectbox(
        "Away Team",
        teams,
        index=teams.index(st.session_state["sel_away"]) if st.session_state["sel_away"] in teams else 1,
        key="main_away_select",
    )
    st.session_state["sel_home"] = home_team
    st.session_state["sel_away"] = away_team

    fetch_live_toggle = c_sel3.checkbox("Fetch Live Web Intel & PL Table", value=True, key="main_live_toggle")
    context_note = st.text_input(
        "Optional Pre-Match Context (Guarded by EntitySanitizer & ±8% ConfidenceAnchor)",
        placeholder="e.g., Home team missing starting striker; midweek Champions League travel.",
        key="main_context_input",
    )

    b1, b2, _ = st.columns([1.2, 1.2, 2.0])
    run_btn = b1.button("Run Prediction (ML + AI Agent)", type="primary", use_container_width=True, key="run_pred_btn")
    log_all_btn = b2.button("Log All 5 Predictors to Ledger", use_container_width=True, key="log_all_btn")

    if home_team == away_team:
        st.warning("Please select two different teams to run predictions.")
        st.stop()

    analysis = asyncio.run(
        analyze_fixture(
            home_team,
            away_team,
            context_note=context_note,
            log_to_ledger=log_all_btn,
            fetch_live=fetch_live_toggle,
        )
    )
    if log_all_btn:
        st.toast(f"Logged all 5 predictor forecasts for {home_team} vs {away_team} to Eval Ledger.")

    pred = analysis["prediction"]
    all_models = analysis["all_models"]
    feats = pred["features_used"]
    live_intel = analysis["live_intel"]

    # Top KPI cards comparing AI Agent vs Ensemble vs LightGBM vs Market
    k1, k2, k3, k4, k5 = st.columns(5)
    for col, key_m, short_lbl in [
        (k1, "ai_agent_guarded", "AI Agent (Guarded)"),
        (k2, "ml_ensemble_calibrated", "Graph-7 Ensemble"),
        (k3, "ml_lgbm_calibrated", "LightGBM"),
        (k4, "ml_logreg", "Logistic Regression"),
        (k5, "market_devigged", "Elo / Market Prior"),
    ]:
        m_res = all_models[key_m]
        verdict_txt = m_res["predicted_outcome"].replace("_", " ").title()
        col.metric(short_lbl, verdict_txt, f"{m_res['confidence']*100:.1f}% conf")

    # Side-by-side grouped chart across all 5 predictors
    st.plotly_chart(
        _multi_model_comparison_chart(all_models, home_team, away_team),
        use_container_width=True,
        key="multi_model_comp_chart",
    )

    # Full comparison table + Live Intel & Analyst Brief
    col_tbl, col_intel = st.columns([1.15, 1.0])
    with col_tbl:
        st.markdown("#### Side-by-Side Predictor Table")
        ens_h = all_models["ml_ensemble_calibrated"]["probabilities"]["home_win"]
        rows = []
        for k in ["ai_agent_guarded", "ml_ensemble_calibrated", "ml_lgbm_calibrated", "ml_logreg", "market_devigged"]:
            m = all_models[k]
            p = m["probabilities"]
            rows.append(
                {
                    "Predictor": MODEL_LABELS.get(k, k),
                    f"{home_team} (1) %": round(p["home_win"] * 100, 1),
                    "Draw (X) %": round(p["draw"] * 100, 1),
                    f"{away_team} (2) %": round(p["away_win"] * 100, 1),
                    "Verdict": m["predicted_outcome"].replace("_", " ").title(),
                    "Confidence %": round(m["confidence"] * 100, 1),
                    "Δ Home vs Ens": f"{(p['home_win'] - ens_h)*100:+.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        st.markdown("#### Pre-Match Quantitative Feature Drivers")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Elo Diff (H-A)": feats["elo_difference"],
                        "Form 3 Diff": feats["form_3_diff"],
                        "Form 5 Diff": feats["form_5_diff"],
                        "PageRank Diff": feats["graph_pagerank_diff"],
                        "Graph Strength Diff": feats["graph_strength_diff"],
                    }
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

    with col_intel:
        st.markdown("#### AI Agent Synthesis & Live Web Intel")
        st.markdown(analysis["analyst_brief"])
        st.caption(
            f"Backend: `{analysis['synthesis_backend']}` · "
            f"Live Source: `{live_intel.get('source', 'offline')}` · "
            f"Confidence Anchor Triggered: `{analysis['guardrails']['guardrail_triggered']}`"
        )

        stds = live_intel.get("live_standings") or {}
        if stds.get("home") or stds.get("away"):
            std_rows = [x for x in [stds.get("home"), stds.get("away")] if x]
            st.markdown("**Live Premier League Table (ESPN)**")
            st.dataframe(pd.DataFrame(std_rows), hide_index=True, use_container_width=True)

        headlines = live_intel.get("headlines") or []
        if headlines:
            with st.expander(f"Live Headlines Fetched ({len(headlines)} snippets)", expanded=True):
                for h in headlines:
                    st.markdown(f"- **[{h.get('origin', 'Web')} · {h.get('published', '')}]** {h.get('title', '')}")

    h_col, a_col = st.columns(2)
    with h_col:
        st.markdown(f"**{home_team} — Last 5 Warehouse Matches**")
        st.dataframe(pd.DataFrame(analysis["home_history"]["recent_matches"]), hide_index=True, use_container_width=True)
    with a_col:
        st.markdown(f"**{away_team} — Last 5 Warehouse Matches**")
        st.dataframe(pd.DataFrame(analysis["away_history"]["recent_matches"]), hide_index=True, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
#  TAB 2: AI AGENT STUDIO (CHAT + LIVE MCP TOOL TRACE)
# ──────────────────────────────────────────────────────────────────────────────
with tab_studio:
    st.subheader("YFoot AI Agent Studio — Conversational MCP Tool-Calling & Guardrail Trace")
    st.caption(
        "Ask about any Premier League fixture or the Arena Leaderboard. Every response runs live "
        "FastMCP tools (`yfoot_predict_match`, `yfoot_team_history`, `yfoot_fetch_live_intel`, "
        "`yfoot_leaderboard`) with transparent step-by-step trace and deterministic ±8% guardrails."
    )

    if "agent_messages" not in st.session_state:
        st.session_state["agent_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **YFoot AI Agent Studio**. Ask me to analyze any Premier League fixture "
                    "(e.g., *\"Analyze Arsenal vs Chelsea\"* or *\"Predict Man City vs Liverpool\"*), "
                    "or ask *\"Who leads the 100-match Arena leaderboard?\"*."
                ),
            }
        ]

    q1, q2, q3 = st.columns(3)
    quick_prompt = None
    if q1.button(f"Analyze {home_team} vs {away_team}", use_container_width=True, key="qp_selected"):
        quick_prompt = f"Analyze {home_team} vs {away_team}"
    if q2.button("Predict Arsenal vs Liverpool", use_container_width=True, key="qp_ars_liv"):
        quick_prompt = "Predict Arsenal vs Liverpool"
    if q3.button("Summarize 100-Match Arena Leaderboard", use_container_width=True, key="qp_board"):
        quick_prompt = "Who leads the 100-match Arena leaderboard?"

    for idx_m, msg in enumerate(st.session_state["agent_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "all_models" in msg:
                st.plotly_chart(
                    _multi_model_comparison_chart(msg["all_models"], msg["home"], msg["away"]),
                    use_container_width=True,
                    key=f"chat_comp_{idx_m}",
                )

    user_prompt = st.chat_input("Ask YFoot Agent (e.g., 'Analyze Arsenal vs Chelsea')...")
    active_prompt = quick_prompt or user_prompt

    if active_prompt:
        st.session_state["agent_messages"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            if "leaderboard" in active_prompt.lower() or "arena" in active_prompt.lower():
                with st.status("Calling MCP tool `yfoot_leaderboard`...", expanded=True) as status:
                    lb = _call_mcp("yfoot_leaderboard")
                    st.write(f"Retrieved **{lb['settled_matches']}** settled fixtures across **{len(lb['standings'])}** predictors.")
                    status.update(label="MCP Tool Trace Complete", state="complete", expanded=False)

                if lb["standings"]:
                    top = lb["standings"][0]
                    lines = [
                        f"### Arena Leaderboard Summary ({lb['settled_matches']} Settled Matches)",
                        f"**Leader:** `{top['predictor']}` with **Mean RPS = {top['mean_rps']:.5f}** and **{top['accuracy_pct']:.1f}%** accuracy.",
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
                    reply = "No settled matches in the Arena Ledger yet. Run `python -m agents.results_settler`."
                st.markdown(reply)
                st.session_state["agent_messages"].append({"role": "assistant", "content": reply})
            else:
                h_parsed, a_parsed = _parse_teams_from_prompt(active_prompt, teams)
                h_use = h_parsed or home_team
                a_use = a_parsed or away_team
                if h_use == a_use:
                    a_use = next(t for t in teams if t != h_use)

                with st.status(f"Executing Live v2 MCP Pipeline for {h_use} vs {a_use}...", expanded=True) as status:
                    st.write(f"1. `yfoot_predict_match(home_team='{h_use}', away_team='{a_use}')`")
                    st.write(f"2. `yfoot_team_history` for **{h_use}** & **{a_use}**")
                    st.write("3. `yfoot_fetch_live_intel` (Google News RSS + ESPN Live PL + `EntitySanitizer`)")
                    res_chat = asyncio.run(
                        analyze_fixture(h_use, a_use, context_note="", log_to_ledger=False, fetch_live=True)
                    )
                    st.write(
                        f"4. `ConfidenceAnchor` guardrail triggered: `{res_chat['guardrails']['guardrail_triggered']}` "
                        f"· Backend: `{res_chat['synthesis_backend']}`"
                    )
                    status.update(label="MCP Tool Trace & Guardrails Complete", state="complete", expanded=False)

                reply = (
                    f"### {h_use} vs {a_use}\n"
                    f"{res_chat['analyst_brief']}\n\n"
                    f"*Live Intel Source: `{res_chat['live_intel'].get('source', 'local')}` · "
                    f"Synthesis: `{res_chat['synthesis_backend']}`*"
                )
                st.markdown(reply)
                msg_idx = len(st.session_state["agent_messages"])
                st.plotly_chart(
                    _multi_model_comparison_chart(res_chat["all_models"], h_use, a_use),
                    use_container_width=True,
                    key=f"chat_comp_{msg_idx}",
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

    with st.expander("Connect External Harness LLMs (Antigravity / Claude Desktop / Cursor) via MCP", expanded=False):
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
#  TAB 3: ARENA LEADERBOARD
# ──────────────────────────────────────────────────────────────────────────────
with tab_arena:
    st.subheader("Head-to-Head Arena: MCP Harness LLM Agent vs Calibrated ML vs Market")
    st.caption(
        "Strict pre-match blind protocol (zero data leakage): predictors only see pre-match Elo, rolling form, "
        "temporal graph features, and market priors — then the Results-Settlement Agent confronts "
        "predictions with real scores to compute Ranked Probability Score (RPS ↓), Log-Loss, Brier, and Accuracy."
    )

    col_btn, _ = st.columns([1, 3])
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
        st.info("No settled Arena matches yet. Run `python -m agents.results_settler`.")

# ──────────────────────────────────────────────────────────────────────────────
#  TAB 4: COHORT INSIGHTS (12 vs 50 vs 100 MATCHES)
# ──────────────────────────────────────────────────────────────────────────────
with tab_cohorts:
    st.subheader("Multi-Cohort Statistical Convergence: 12 vs 50 vs 100 Blind Matches")
    st.caption(
        "Compare how predictor rankings, Mean RPS, and Accuracy evolve as sample size grows from "
        "a 12-match sprint to a 50-match pilot and a 100-match blind benchmark (all strictly out-of-sample)."
    )

    if board["audit_rows"]:
        full_audit = pd.DataFrame(board["audit_rows"])
        total_m = int(board["settled_matches"])
        cohorts = [c for c in [12, 50, 100] if total_m >= c]
        if not cohorts:
            cohorts = [total_m]

        selected_n = st.radio(
            "Inspect Cohort Window",
            options=cohorts,
            index=len(cohorts) - 1,
            horizontal=True,
            format_func=lambda n: f"{n} Matches",
            key="cohort_selector",
        )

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
                title="Mean RPS Convergence Across Cohorts (12 → 50 → 100, Lower is Better ↓)",
                yaxis_title="Mean RPS",
                height=360,
                margin=dict(l=20, r=20, t=42, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_conv, use_container_width=True, key="cohort_convergence_rps")

        with c_right:
            sel_standings, sel_sub = _compute_cohort_standings(full_audit, selected_n)
            st.plotly_chart(
                _leaderboard_rps_chart(
                    sel_standings, title=f"Cohort N={selected_n} — Mean RPS Standings"
                ),
                use_container_width=True,
                key="cohort_selected_bar",
            )

        st.markdown(f"#### Detailed Standings — First `{selected_n}` Chronological Matches")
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
            use_container_width=True,
        )

        ag_sub = sel_sub[sel_sub["predictor"] == "antigravity-mcp-agent"]
        mk_sub = sel_sub[sel_sub["predictor"] == "market_devigged"]
        if not ag_sub.empty and not mk_sub.empty:
            actual_draw_rate = float((ag_sub["actual_outcome"] == "draw").mean()) * 100.0
            agent_draw_prob = float(ag_sub["prob_draw"].mean()) * 100.0
            rps_edge = float(mk_sub["rps"].mean() - ag_sub["rps"].mean())
            st.info(
                f"**Key Takeaways (N={selected_n}):**\n"
                f"- **Calibration vs Market:** `antigravity-mcp-agent` outperforms devigged bookmakers by "
                f"**`{rps_edge:+.5f}` RPS** (positive = agent wins), driven by tempered probabilities on upset-prone fixtures.\n"
                f"- **Draw Calibration:** Real draw frequency is **{actual_draw_rate:.1f}%** vs agent average predicted draw probability **{agent_draw_prob:.1f}%**.\n"
                f"- **Sample Size Discipline:** Notice how extreme swings at `N=12` compress into stable rankings by `N=100`."
            )
    else:
        st.info("No settled cohort data found. Run `python -m agents.results_settler`.")

# ──────────────────────────────────────────────────────────────────────────────
#  TAB 5: COUNTERFACTUAL WHAT-IF LAB
# ──────────────────────────────────────────────────────────────────────────────
with tab_whatif:
    st.subheader(f"Interactive Counterfactual What-If Lab — {home_team} vs {away_team}")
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

# ──────────────────────────────────────────────────────────────────────────────
#  TAB 6: TEMPORAL GRAPH EXPLORER
# ──────────────────────────────────────────────────────────────────────────────
with tab_graph:
    g_fig, pr_table = _graph_network_chart(yfoot_srv.DB_PATH, home_team, away_team)
    g_left, g_right = st.columns([1.8, 1.0])
    with g_left:
        st.plotly_chart(g_fig, use_container_width=True, key="temporal_graph_chart")
    with g_right:
        st.markdown("**365-Day NetworkX PageRank Standings**")
        st.dataframe(pr_table, use_container_width=True, height=500)

# ──────────────────────────────────────────────────────────────────────────────
#  TAB 7: TEMPORAL CV PROOF & EVAL LEDGER
# ──────────────────────────────────────────────────────────────────────────────
with tab_proof:
    st.subheader("Leak-Free Chronological Benchmark (Walk-Forward CV)")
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

    st.divider()
    st.subheader("Isolated DuckDB Evaluation Ledger")
    summary = _call_mcp("yfoot_eval_summary", {"limit": 100})
    st.metric("Total Logged Forecasts", summary["total_entries"])
    if summary["recent"]:
        st.dataframe(pd.DataFrame(summary["recent"]), hide_index=True, use_container_width=True)
    else:
        st.info("No forecasts logged yet. Click **Log All 5 Predictors to Ledger** in the Match Predictor tab.")
