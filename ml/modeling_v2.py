"""
ml/modeling_v2.py
=================
Leak-free temporal ML & probability calibration pipeline for YFoot Lite.

Demonstrates:
  1. Strictly chronological train / calibration / held-out test splits (zero leakage).
  2. Proper sports forecasting evaluation:
     - Ranked Probability Score (RPS, Constantinou & Fenton 2012)
     - Multi-class Log-Loss & Brier Score
     - Expected Calibration Error (ECE)
     - Power-devigged Bookmaker Market reference
  3. Post-hoc Temperature Scaling fitted strictly on a prior temporal calibration window.
  4. Compact joblib model bundle -> `models_v2/yfoot_lite_bundle.joblib`
     and JSON report -> `models_v2/benchmark_v2_report.json`.
"""

from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("YFOOT_DB_PATH", str(ROOT_DIR / "yfoot_lite.duckdb")))
OUT_DIR = Path(os.getenv("YFOOT_MODELS_DIR", str(ROOT_DIR / "models_v2")))

# Label convention: 0 = Home Win, 1 = Away Win, 2 = Draw
CLASS_NAMES = {0: "Home Win", 1: "Away Win", 2: "Draw"}

BASE_FEATURES = [
    "elo_difference",
    "form_3_diff",
    "form_5_diff",
    "implied_prob_home",
    "implied_prob_away",
]

GRAPH_FEATURES = [
    "graph_pagerank_diff",
    "graph_strength_diff",
]

ALL_FEATURES = BASE_FEATURES + GRAPH_FEATURES


# ──────────────────────────────────────────────────────────────────────────────
#  SPORTS FORECASTING METRICS & CALIBRATION
# ──────────────────────────────────────────────────────────────────────────────

def _to_ordinal_hda(probs_012: np.ndarray) -> np.ndarray:
    """Reorder [0:Home, 1:Away, 2:Draw] -> ordinal [Home, Draw, Away] for RPS."""
    return probs_012[:, [0, 2, 1]]


def _y_to_ordinal_idx(y_012: np.ndarray) -> np.ndarray:
    mapping = {0: 0, 2: 1, 1: 2}
    return np.array([mapping[int(v)] for v in y_012], dtype=int)


def rps_per_match(y_012: np.ndarray, probs_012: np.ndarray) -> np.ndarray:
    """Ranked Probability Score per match (lower is better; 0 = perfect)."""
    p_hda = np.clip(_to_ordinal_hda(probs_012), 1e-12, 1.0)
    p_hda = p_hda / p_hda.sum(axis=1, keepdims=True)
    y_ord = _y_to_ordinal_idx(y_012)
    o = np.zeros_like(p_hda)
    o[np.arange(len(y_ord)), y_ord] = 1.0
    cum_p = np.cumsum(p_hda, axis=1)[:, :-1]
    cum_o = np.cumsum(o, axis=1)[:, :-1]
    return 0.5 * np.sum((cum_p - cum_o) ** 2, axis=1)


def multiclass_brier(y_012: np.ndarray, probs_012: np.ndarray) -> float:
    o = np.zeros_like(probs_012)
    o[np.arange(len(y_012)), y_012.astype(int)] = 1.0
    return float(np.mean(np.sum((probs_012 - o) ** 2, axis=1)))


def expected_calibration_error(
    y_012: np.ndarray, probs_012: np.ndarray, n_bins: int = 10
) -> float:
    confs = np.max(probs_012, axis=1)
    preds = np.argmax(probs_012, axis=1)
    accs = (preds == y_012).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > edges[i]) & (confs <= edges[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def power_devig(implied_probs: np.ndarray) -> np.ndarray:
    """Remove bookmaker overround via power method (Shin/Clarke approximation)."""
    out = np.zeros_like(implied_probs, dtype=float)
    for i, row in enumerate(implied_probs):
        p = np.clip(np.asarray(row, dtype=float), 1e-6, 1.0)
        if np.sum(p) <= 1.0:
            out[i] = p / np.sum(p)
            continue
        res = minimize_scalar(
            lambda k: (np.sum(p**k) - 1.0) ** 2, bounds=(0.5, 2.5), method="bounded"
        )
        p_fair = p ** float(res.x)
        out[i] = p_fair / np.sum(p_fair)
    return out


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling on log-probabilities."""
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / max(float(temperature), 1e-3)
    logits -= np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.sum(ex, axis=1, keepdims=True)


def fit_temperature(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Fit scalar temperature T minimizing NLL on a chronological calibration window."""
    res = minimize_scalar(
        lambda t: log_loss(y_val, apply_temperature(probs_val, t), labels=[0, 1, 2]),
        bounds=(0.4, 3.0),
        method="bounded",
    )
    return float(res.x)


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return {
        "rps": round(float(np.mean(rps_per_match(y_true, p))), 5),
        "log_loss": round(float(log_loss(y_true, p, labels=[0, 1, 2])), 5),
        "brier": round(multiclass_brier(y_true, p), 5),
        "ece": round(expected_calibration_error(y_true, p), 5),
        "accuracy": round(float(accuracy_score(y_true, np.argmax(p, axis=1))), 5),
    }


# ──────────────────────────────────────────────────────────────────────────────
#  DATASET & TRAINING PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def load_dataset(db_path: Path = DB_PATH) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT *
            FROM mart_match_features
            WHERE home_score IS NOT NULL AND away_score IS NOT NULL
            ORDER BY date_dt ASC, match_id ASC
            """
        ).df()
    finally:
        con.close()

    df["date_dt"] = pd.to_datetime(df["date_dt"])
    df["y_multi"] = np.where(
        df["home_score"] > df["away_score"],
        0,
        np.where(df["home_score"] < df["away_score"], 1, 2),
    )
    return df


def _make_lgbm() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=11,
        min_child_samples=25,
        subsample=0.8,
        colsample_bytree=0.85,
        random_state=42,
        verbose=-1,
    )


def _make_logreg():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=1000, random_state=42),
    )


def train_and_export(db_path: Path = DB_PATH, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(db_path)

    # Strictly chronological split: 60% train / 15% calibration / 25% held-out test
    n = len(df)
    i_cal = int(n * 0.60)
    i_test = int(n * 0.75)

    train_df = df.iloc[:i_cal]
    cal_df = df.iloc[i_cal:i_test]
    test_df = df.iloc[i_test:]

    medians = train_df[ALL_FEATURES].median().to_dict()

    def _X(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        return frame[cols].fillna(medians)

    y_tr = train_df["y_multi"].to_numpy()
    y_cal = cal_df["y_multi"].to_numpy()
    y_te = test_df["y_multi"].to_numpy()

    # 1. Base-5 LightGBM
    m_base = _make_lgbm().fit(_X(train_df, BASE_FEATURES), y_tr)
    t_base = fit_temperature(y_cal, m_base.predict_proba(_X(cal_df, BASE_FEATURES)))
    p_base_te = apply_temperature(m_base.predict_proba(_X(test_df, BASE_FEATURES)), t_base)

    # 2. Graph-7 LightGBM (Base-5 + 2 conservative graph features)
    m_graph_lgb = _make_lgbm().fit(_X(train_df, ALL_FEATURES), y_tr)
    t_graph = fit_temperature(y_cal, m_graph_lgb.predict_proba(_X(cal_df, ALL_FEATURES)))
    p_graph_te = apply_temperature(m_graph_lgb.predict_proba(_X(test_df, ALL_FEATURES)), t_graph)

    # 3. Graph-7 Logistic Regression + Calibrated Blend (0.45 LGBM + 0.55 LogReg)
    m_graph_lr = _make_logreg().fit(_X(train_df, ALL_FEATURES), y_tr)
    p_lr_cal = m_graph_lr.predict_proba(_X(cal_df, ALL_FEATURES))
    p_lr_te = m_graph_lr.predict_proba(_X(test_df, ALL_FEATURES))

    blend_cal = 0.45 * apply_temperature(m_graph_lgb.predict_proba(_X(cal_df, ALL_FEATURES)), t_graph) + 0.55 * p_lr_cal
    t_ens = fit_temperature(y_cal, blend_cal)
    p_ens_te = apply_temperature(0.45 * p_graph_te + 0.55 * p_lr_te, t_ens)

    # 4. Bookmaker devigged reference (0=H, 1=A, 2=D)
    mkt_raw = test_df[["implied_prob_home", "implied_prob_away", "implied_prob_draw"]].fillna(1.0 / 3.0).to_numpy()
    p_mkt_te = power_devig(mkt_raw)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_matches": int(n),
        "split_sizes": {"train": int(len(train_df)), "calibration": int(len(cal_df)), "test": int(len(test_df))},
        "test_window": f"{str(test_df['date_dt'].min())[:10]} -> {str(test_df['date_dt'].max())[:10]}",
        "features": {"base": BASE_FEATURES, "graph": GRAPH_FEATURES},
        "temperatures": {
            "base_lgbm": round(t_base, 4),
            "graph_lgbm": round(t_graph, 4),
            "graph_ensemble": round(t_ens, 4),
        },
        "metrics": {
            "market_devigged": evaluate_probs(y_te, p_mkt_te),
            "base_5_lgbm_calibrated": evaluate_probs(y_te, p_base_te),
            "graph_7_lgbm_calibrated": evaluate_probs(y_te, p_graph_te),
            "graph_7_ensemble_calibrated": evaluate_probs(y_te, p_ens_te),
        },
    }

    # Strict out-of-sample models (trained ONLY on matches before the test window)
    oos_df = pd.concat([train_df, cal_df], ignore_index=True)
    oos_X = _X(oos_df, ALL_FEATURES)
    oos_y = oos_df["y_multi"].to_numpy()
    oos_lgb = _make_lgbm().fit(oos_X, oos_y)
    oos_lr = _make_logreg().fit(oos_X, oos_y)

    # Refit final production models on full dataset (preserving temporal temperatures)
    full_X = _X(df, ALL_FEATURES)
    full_y = df["y_multi"].to_numpy()
    final_lgb = _make_lgbm().fit(full_X, full_y)
    final_lr = _make_logreg().fit(full_X, full_y)

    bundle = {
        "features": ALL_FEATURES,
        "medians": medians,
        "lgbm": final_lgb,
        "logreg": final_lr,
        "lgbm_oos": oos_lgb,
        "logreg_oos": oos_lr,
        "oos_cutoff_date": str(test_df["date_dt"].min().date()),
        "temperature_lgbm": t_graph,
        "temperature_ensemble": t_ens,
        "blend_weight_lgbm": 0.45,
        "class_names": CLASS_NAMES,
        "trained_at_utc": report["generated_at_utc"],
    }

    bundle_path = out_dir / "yfoot_lite_bundle.joblib"
    report_path = out_dir / "benchmark_v2_report.json"
    joblib.dump(bundle, bundle_path, compress=3)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[ML] Saved {bundle_path.name} & {report_path.name}")
    for name, m in report["metrics"].items():
        print(f"  - {name:<28} RPS={m['rps']:.4f}  LogLoss={m['log_loss']:.4f}  ECE={m['ece']:.4f}  Acc={m['accuracy']*100:.1f}%")
    return report


if __name__ == "__main__":
    train_and_export()
