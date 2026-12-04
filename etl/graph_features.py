"""
etl/graph_features.py
=====================
Conservative, leak-free temporal graph feature extractor for YFoot Lite.

Builds a rolling time-decayed directed match graph strictly on historical
matches in `[snapshot_date - window_days, snapshot_date)` and extracts two
interpretable baseline network signals:
  1. `graph_pagerank_diff`  — Home minus Away weighted PageRank
  2. `graph_strength_diff`  — Home minus Away weighted out-strength
"""

from __future__ import annotations

from typing import Any, Dict

import networkx as nx
import numpy as np
import pandas as pd


def build_match_graph(
    df: pd.DataFrame,
    before_date: str | pd.Timestamp,
    window_days: int = 365,
    decay_lambda: float = 0.5,
) -> nx.DiGraph:
    """Build a time-decayed weighted DiGraph from matches strictly before `before_date`."""
    cutoff = pd.to_datetime(before_date)
    start_date = cutoff - pd.Timedelta(days=window_days)

    mask = (df["date_dt"] >= start_date) & (df["date_dt"] < cutoff)
    history = df.loc[mask]

    G = nx.DiGraph()
    if history.empty:
        return G

    days_ago = (cutoff - history["date_dt"]).dt.days.to_numpy(dtype=float)
    decays = np.exp(-decay_lambda * days_ago / 365.0)

    weights: Dict[tuple[Any, Any], float] = {}
    for h_id, a_id, hs, as_, decay in zip(
        history["home_team_id"].to_numpy(),
        history["away_team_id"].to_numpy(),
        history["home_score"].to_numpy(dtype=float),
        history["away_score"].to_numpy(dtype=float),
        decays,
    ):
        if hs > as_:
            w = (1.0 + abs(hs - as_)) * decay
            weights[(h_id, a_id)] = weights.get((h_id, a_id), 0.0) + w
        elif as_ > hs:
            w = (1.0 + abs(hs - as_)) * decay
            weights[(a_id, h_id)] = weights.get((a_id, h_id), 0.0) + w
        else:
            w = 0.5 * decay
            weights[(h_id, a_id)] = weights.get((h_id, a_id), 0.0) + w
            weights[(a_id, h_id)] = weights.get((a_id, h_id), 0.0) + w

    for (u, v), w in weights.items():
        G.add_edge(u, v, weight=float(w))

    return G


def enrich_with_graph_features(
    df: pd.DataFrame,
    window_days: int = 365,
    step_days: int = 7,
) -> pd.DataFrame:
    """
    Enrich a chronological match DataFrame with two conservative temporal graph features.
    Recomputes graph snapshots every `step_days` days strictly prior to matchday.
    """
    df = df.copy()
    if "date_dt" not in df.columns:
        df["date_dt"] = pd.to_datetime(
            df["date_id"].astype(str), format="%Y%m%d", errors="coerce"
        )
    df = df.sort_values(["date_dt", "match_id"]).reset_index(drop=True)

    pr_home = np.zeros(len(df), dtype=float)
    pr_away = np.zeros(len(df), dtype=float)
    pr_diff = np.zeros(len(df), dtype=float)
    str_diff = np.zeros(len(df), dtype=float)

    last_snapshot: pd.Timestamp | None = None
    cached_pr: Dict[Any, float] = {}
    cached_out: Dict[Any, float] = {}
    snapshots = 0

    for idx, (dt_val, h_id, a_id) in enumerate(
        zip(
            df["date_dt"].to_numpy(),
            df["home_team_id"].to_numpy(),
            df["away_team_id"].to_numpy(),
        )
    ):
        current_date = pd.Timestamp(dt_val)
        if pd.isna(current_date):
            continue

        if last_snapshot is None or (current_date - last_snapshot).days >= step_days:
            G = build_match_graph(df, current_date, window_days=window_days)
            if G.number_of_edges() > 0:
                # Edges point Winner -> Loser; reverse so PageRank flows Loser -> Winner (top teams rank #1)
                cached_pr = nx.pagerank(G.reverse(), weight="weight", alpha=0.85)
                cached_out = {n: float(w) for n, w in G.out_degree(weight="weight")}
            else:
                cached_pr, cached_out = {}, {}
            last_snapshot = current_date
            snapshots += 1

        ph = float(cached_pr.get(h_id, 0.0))
        pa = float(cached_pr.get(a_id, 0.0))
        pr_home[idx] = ph
        pr_away[idx] = pa
        pr_diff[idx] = ph - pa
        str_diff[idx] = float(cached_out.get(h_id, 0.0)) - float(cached_out.get(a_id, 0.0))

    df["graph_pagerank_home"] = pr_home
    df["graph_pagerank_away"] = pr_away
    df["graph_pagerank_diff"] = pr_diff
    df["graph_strength_diff"] = str_diff
    print(f"[Graph] Enriched {len(df)} matches across {snapshots} leak-free snapshots.")
    return df
