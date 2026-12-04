# YFoot Lite — Sports Analytics, Calibrated ML & Agentic AI (Live v2 Showcase)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org)
[![FastMCP](https://img.shields.io/badge/MCP-FastMCP%203.x-111111)](https://github.com/jlowin/fastmcp)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**YFoot Lite** is a compact, 100% reproducible public showcase of the **YFoot** football analytics and agentic intelligence platform (built on a 3-season Premier League sample: 1,140 matches, 2022–2025). It demonstrates five core disciplines in one clean codebase:

| Pillar | What's Demonstrated | Key Modules |
| :--- | :--- | :--- |
| **1. ETL & Data Engineering** | Bronze Parquet (~62 KB) -> Silver DuckDB Star Schema (`dim_team`, `dim_date`, `dim_stadium`, `fact_match`) -> Gold Feature Store with automated quality & anti-leakage checks | [`etl/pipeline.py`](etl/pipeline.py) |
| **2. Conservative Graph Features** | Rolling 365-day time-decayed NetworkX directed match graph (strict `date < match_date` cutoff) extracting baseline PageRank & weighted strength differentials | [`etl/graph_features.py`](etl/graph_features.py) |
| **3. Data Science & Calibration** | Strictly chronological train / calibration / test splits, LightGBM + Logistic Regression ensemble, post-hoc Temperature Scaling, RPS, Log-Loss, Brier, ECE & power-devigged market benchmark | [`ml/modeling_v2.py`](ml/modeling_v2.py) |
| **4. Agentic AI (Live v2)** | FastMCP 3.x server (`stdio` & Streamable HTTP) exposing 5 structured tools, schema resource, verdict prompt, DuckDB Eval Ledger, deterministic guardrails (`EntitySanitizer`, `ConfidenceAnchor`, `TTLCache`), and an end-to-end demo agent | [`mcp_server/server.py`](mcp_server/server.py), [`agents/`](agents/) |
| **5. Interactive Visualization** | **YFoot Lite // Live Agent v2** Streamlit dashboard: 1X2 Probability Simplex, `@st.fragment` Counterfactual What-If Lab, Temporal Graph Explorer, Temporal CV Proof & Eval Ledger | [`app/dashboard_live_v2.py`](app/dashboard_live_v2.py) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Bronze["Bronze Layer (data/raw/ ~64 KB)"]
        P1["pl_matches_sample.parquet\n(3 PL seasons, 1,140 matches)"]
        P2["stadiums.csv"]
    end

    subgraph SilverGold["Silver & Gold (DuckDB + NetworkX)"]
        DW["Star Schema\ndim_team · dim_date · dim_stadium · fact_match"]
        GF["Conservative Temporal Graph\nRolling PageRank & Out-Strength (no leakage)"]
        FS["Gold Feature Store\nmart_match_features"]
    end

    subgraph ML["Data Science (ml/modeling_v2.py)"]
        CV["Chronological Split (60 / 15 / 25)\nLightGBM + Logistic Regression"]
        CAL["Post-hoc Temperature Scaling\nRPS · Log-Loss · Brier · ECE"]
        ART["yfoot_lite_bundle.joblib\nbenchmark_v2_report.json"]
    end

    subgraph Agentic["Agentic Live v2 (FastMCP + Guardrails)"]
        MCP["FastMCP 3.x Server\n5 Structured Tools + Eval Ledger"]
        GRD["Deterministic Guardrails\nEntitySanitizer · ConfidenceAnchor · TTLCache"]
        AGT["Live v2 Demo Agent\nMCP Client + Optional LLM Synthesis"]
    end

    subgraph UI["Visualization (Streamlit)"]
        DASH["YFoot Lite // Live Agent v2\nSimplex · What-If Lab · Graph · Ledger"]
    end

    Bronze --> DW --> GF --> FS
    FS --> CV --> CAL --> ART
    FS --> MCP
    ART --> MCP
    GRD --> AGT
    MCP <--> AGT
    MCP <--> DASH
```

---

## Leak-Free Temporal Benchmark (3-Season Sample, Held-Out Test n = 285)

Evaluated strictly out-of-sample on the final chronological test window (`2024-10-20 -> 2025-05-25`, zero random-split leakage):

| Model | RPS ↓ | Log-Loss ↓ | Brier ↓ | ECE ↓ | Accuracy ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base-5 LightGBM (Calibrated) | 0.2125 | 1.0272 | 0.6140 | 0.0326 | 51.6% |
| **Graph-7 Ensemble (Calibrated)** | **0.2099** | **1.0165** | **0.6088** | **0.0566** | **51.9%** |
| Devigged Bookmaker Market (Reference) | 0.2048 | 0.9870 | 0.5944 | 0.0731 | 54.7% |

---

## Quickstart

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` to enable Gemini synthesis (`GEMINI_API_KEY`). **No API keys are required** — ETL, ML training, the FastMCP server, the demo agent, tests, and the Streamlit dashboard all run 100% locally.

### 2. Build the DuckDB Warehouse & Train Calibrated Models (~4 seconds)

```bash
make setup
# Runs:
#   python -m etl.pipeline      # Bronze -> Silver Star Schema -> Gold Graph Feature Store
#   python -m ml.modeling_v2    # Chronological Split + Temperature Calibration -> models_v2/
```

### 3. Launch the Interactive Dashboard or CLI Demo Agent

```bash
# Streamlit Live v2 Dashboard
make app

# CLI Demo Agent (MCP tool-calling + Guardrails + Grounded Brief)
python -m agents.demo_agent "Arsenal" "Liverpool" --log
```

### 4. Run the FastMCP Server (for Claude Desktop / Cursor / Antigravity / Custom Agents)

```bash
make mcp        # stdio transport (default)
make mcp-http   # Streamable HTTP on http://127.0.0.1:8765/mcp
```

### 5. Run the Automated Test Suite

```bash
make test
```

---

## Beyond YFoot Lite — Private R&D & Full Platform

This repository is intentionally scoped as a lightweight, self-contained showcase. The full internal **YFoot** research and production platform extends this foundation across several active R&D tracks:

- **Mixture-of-Experts (MoE) & Multi-Agent Orchestration:** Specialized agent routing across statistical, market-implied, and qualitative reasoning experts with white-box trace auditing and local Apple Silicon / SLM inference.
- **Higher-Order Graph Representation Learning:** Moving beyond conservative PageRank baselines toward richer temporal topological dynamics and match-centric Graph Neural Networks (GNNs).
- **Live Data Ingestion Pipelines:** Automated real-time ingestion of Elo ratings, market odds, squad availability, and pre-match intelligence with entity-level hallucination guardrails.
- **Closed-Loop Reinforcement & Calibration Feedback:** Continuous post-match ledger resolution, calibration drift tracking, and reinforcement-style policy refinement over historical agent decisions.

---

## License

Released under the [MIT License](LICENSE).
