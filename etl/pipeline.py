"""
etl/pipeline.py
===============
Reproducible Medallion ETL pipeline for YFoot Lite (3-Season Premier League Showcase).

Layers:
  - Bronze (data/raw/): Compact Parquet & CSV sample (~64 KB).
  - Silver (DuckDB Star Schema): dim_team, dim_date, dim_stadium, fact_match.
  - Gold (Feature Store): mart_match_features (5 public base features + 2 conservative
    temporal NetworkX graph features with strict date < match_date anti-leakage).

Usage:
    python -m etl.pipeline
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import duckdb

from etl.graph_features import enrich_with_graph_features

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DEFAULT_DB_PATH = Path(os.getenv("YFOOT_DB_PATH", str(ROOT_DIR / "yfoot_lite.duckdb")))


def validate_bronze_inputs(raw_dir: Path) -> dict[str, Path]:
    required = {
        "matches": raw_dir / "pl_matches_sample.parquet",
        "stadiums": raw_dir / "stadiums.csv",
    }
    missing = [k for k, p in required.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Bronze inputs in {raw_dir}: {', '.join(missing)}")
    return required


def build_silver_star_schema(con: duckdb.DuckDBPyConnection, paths: dict[str, Path]) -> dict[str, int]:
    matches_p = str(paths["matches"]).replace("'", "''")
    stadiums_p = str(paths["stadiums"]).replace("'", "''")

    con.execute(
        f"""
        CREATE OR REPLACE TABLE stg_matches AS
        SELECT DISTINCT *
        FROM read_parquet('{matches_p}')
        WHERE match_id IS NOT NULL
          AND home_team_id IS NOT NULL
          AND away_team_id IS NOT NULL
        ORDER BY date_id ASC, match_id ASC
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE dim_stadium AS
        SELECT * FROM read_csv_auto('{stadiums_p}', HEADER=TRUE)
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE dim_team AS
        SELECT team_id, ANY_VALUE(team_name) AS team_name
        FROM (
            SELECT home_team_id AS team_id, home_name AS team_name FROM stg_matches
            UNION ALL
            SELECT away_team_id AS team_id, away_name AS team_name FROM stg_matches
        )
        GROUP BY team_id
        ORDER BY team_name
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE dim_date AS
        SELECT DISTINCT
            date_id,
            CAST(STRPTIME(CAST(date_id AS VARCHAR), '%Y%m%d') AS DATE) AS full_date,
            EXTRACT(YEAR FROM STRPTIME(CAST(date_id AS VARCHAR), '%Y%m%d')) AS year,
            EXTRACT(MONTH FROM STRPTIME(CAST(date_id AS VARCHAR), '%Y%m%d')) AS month,
            DAYNAME(STRPTIME(CAST(date_id AS VARCHAR), '%Y%m%d')) AS day_name
        FROM stg_matches
        ORDER BY date_id
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE fact_match AS
        SELECT
            match_id,
            date_id,
            home_team_id,
            away_team_id,
            home_score,
            away_score,
            CASE
                WHEN home_score > away_score THEN 'H'
                WHEN away_score > home_score THEN 'A'
                ELSE 'D'
            END AS result,
            home_elo,
            away_elo,
            implied_prob_home,
            implied_prob_draw,
            implied_prob_away,
            bookmaker_margin
        FROM stg_matches
        ORDER BY date_id ASC, match_id ASC
        """
    )

    tables = ["dim_team", "dim_date", "dim_stadium", "fact_match"]
    return {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def build_gold_feature_mart(
    con: duckdb.DuckDBPyConnection,
    window_days: int = 365,
    step_days: int = 7,
) -> int:
    df = con.execute("SELECT * FROM stg_matches ORDER BY date_id ASC, match_id ASC").df()
    df_gold = enrich_with_graph_features(df, window_days=window_days, step_days=step_days)
    con.register("_gold_view", df_gold)
    con.execute(
        """
        CREATE OR REPLACE TABLE mart_match_features AS
        SELECT * FROM _gold_view
        ORDER BY date_dt ASC, match_id ASC
        """
    )
    con.unregister("_gold_view")
    con.execute("DROP TABLE IF EXISTS stg_matches")
    return int(con.execute("SELECT COUNT(*) FROM mart_match_features").fetchone()[0])


def run_quality_checks(con: duckdb.DuckDBPyConnection) -> dict[str, object]:
    n_fact = int(con.execute("SELECT COUNT(*) FROM fact_match").fetchone()[0])
    n_gold = int(con.execute("SELECT COUNT(*) FROM mart_match_features").fetchone()[0])
    assert n_gold > 0 and n_gold == n_fact, f"Row mismatch: fact={n_fact} vs gold={n_gold}"

    null_keys = int(
        con.execute(
            "SELECT COUNT(*) FROM mart_match_features WHERE match_id IS NULL OR date_dt IS NULL"
        ).fetchone()[0]
    )
    assert null_keys == 0, f"Found {null_keys} NULL keys"

    n_teams = int(con.execute("SELECT COUNT(*) FROM dim_team").fetchone()[0])
    dmin, dmax = con.execute(
        "SELECT MIN(date_dt), MAX(date_dt) FROM mart_match_features"
    ).fetchone()
    return {
        "rows_gold": n_gold,
        "distinct_teams": n_teams,
        "date_range": f"{str(dmin)[:10]} -> {str(dmax)[:10]}",
        "null_keys": null_keys,
    }


def run_pipeline(
    db_path: Path = DEFAULT_DB_PATH,
    raw_dir: Path = RAW_DIR,
    window_days: int = 365,
    step_days: int = 7,
) -> dict[str, object]:
    t0 = time.perf_counter()
    paths = validate_bronze_inputs(raw_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path))
    try:
        counts = build_silver_star_schema(con, paths)
        n_gold = build_gold_feature_mart(con, window_days=window_days, step_days=step_days)
        counts["mart_match_features"] = n_gold
        qc = run_quality_checks(con)
    finally:
        con.close()

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[ETL] Built {db_path.name} in {elapsed}s | QC: {qc}")
    return {"db_path": str(db_path), "elapsed_sec": elapsed, "counts": counts, "qc": qc}


def main() -> None:
    parser = argparse.ArgumentParser(description="YFoot Lite Medallion ETL Pipeline")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--window-days", type=int, default=365)
    parser.add_argument("--step-days", type=int, default=7)
    args = parser.parse_args()
    run_pipeline(args.db, args.raw_dir, args.window_days, args.step_days)


if __name__ == "__main__":
    main()
