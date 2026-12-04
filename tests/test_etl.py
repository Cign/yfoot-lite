"""Tests for the Medallion ETL pipeline and conservative temporal graph features."""

from pathlib import Path

import duckdb

from etl.pipeline import RAW_DIR, run_pipeline


def test_etl_medallion_pipeline_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "test_yfoot_lite.duckdb"
    result = run_pipeline(db_path=db_path, raw_dir=RAW_DIR, window_days=365, step_days=14)

    assert db_path.exists()
    assert result["qc"]["rows_gold"] == 1140
    assert result["qc"]["null_keys"] == 0
    assert result["qc"]["distinct_teams"] >= 20

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert {"dim_team", "dim_date", "dim_stadium", "fact_match", "mart_match_features"}.issubset(tables)
        cols = {r[0] for r in con.execute("DESCRIBE mart_match_features").fetchall()}
        assert {"graph_pagerank_diff", "graph_strength_diff"}.issubset(cols)
    finally:
        con.close()
