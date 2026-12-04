# YFoot Lite — Sports Analytics, Calibrated ML & Agentic AI (Live v2 Showcase)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org)
[![FastMCP](https://img.shields.io/badge/MCP-FastMCP%203.x-111111)](https://github.com/jlowin/fastmcp)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**YFoot Lite** is a compact, 100% reproducible public showcase of the **YFoot** football analytics and agentic intelligence platform (built on a 3-season Premier League sample: 1,140 matches, 2022–2025). It demonstrates five core engineering disciplines in one clean codebase:

| Pillar | What's Demonstrated | Key Modules |
| :--- | :--- | :--- |
| **1. ETL & Data Engineering** | Bronze Parquet (~62 KB) -> Silver DuckDB Star Schema (`dim_team`, `dim_date`, `dim_stadium`, `fact_match`) -> Gold Feature Store with automated quality & anti-leakage checks | [`etl/pipeline.py`](etl/pipeline.py) |
| **2. Conservative Graph Features** | Rolling 365-day time-decayed NetworkX directed match graph (strict `date < match_date` cutoff) extracting baseline PageRank & weighted strength differentials | [`etl/graph_features.py`](etl/graph_features.py) |
| **3. Data Science & Calibration** | Strictly chronological train / calibration / test splits, LightGBM + Logistic Regression ensemble, post-hoc Temperature Scaling, RPS, Log-Loss, Brier, ECE & power-devigged market benchmark | [`ml/modeling_v2.py`](ml/modeling_v2.py) |
| **4. Agentic AI (Live v2 & Arena)** | FastMCP 3.x server (`stdio` & Streamable HTTP) with 10 tools (including strict blind pre-match fixtures, guarded live intel fetcher, and automated **Results-Settlement Agent**), deterministic guardrails (`EntitySanitizer`, `ConfidenceAnchor`, `TTLCache`), and Head-to-Head Leaderboard | [`mcp_server/server.py`](mcp_server/server.py), [`agents/`](agents/) |
| **5. Interactive Visualization** | **YFoot Lite // Live Agent v2** Streamlit OS: **AI Agent Studio** (chat + live MCP tool trace), **Arena Leaderboard**, **Cohort Insights (12 / 50 / 100)**, `@st.fragment` What-If Lab, Temporal Graph Explorer & Eval Ledger | [`app/dashboard_live_v2.py`](app/dashboard_live_v2.py) |

---

## System Architecture

![YFoot Lite — End-to-End Data, ML & Agentic AI Architecture](docs/assets/yfoot_system_architecture.jpg)

---

## Head-to-Head Blind Arena: MCP Harness LLM Agent vs Calibrated ML vs Market

To evaluate the Agentic Live v2 architecture rigorously without data leakage, all five predictors are evaluated on **strictly pre-match blind fixtures** (`2024-11-02 -> 2025-01-04`) using out-of-sample ML models (trained strictly prior to `2024-11-02`), then confronted with real match scores by [`agents/results_settler.py`](agents/results_settler.py):

### 100-Match Blind Benchmark (`N = 100`, 500 Settled Forecasts, Zero Leakage)

| Rank | Predictor | Matches | Mean RPS ↓ | Log-Loss ↓ | Brier ↓ | Accuracy ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1** | **`antigravity-mcp-agent`** *(Harness LLM via MCP)* | 100 | **0.20179** | **1.00005** | **0.60158** | **50.00%** |
| 🥈 2 | **`ml_lgbm_calibrated`** *(Strict OOS LightGBM)* | 100 | 0.20918 | 1.03634 | 0.62559 | 49.00% |
| 🥉 3 | **`ml_ensemble_calibrated`** *(Strict OOS Ensemble)* | 100 | 0.21129 | 1.04485 | 0.62779 | 49.00% |
| 4 | **`market_devigged`** *(Bookmaker Reference)* | 100 | 0.21143 | 1.03853 | 0.62638 | 49.00% |
| 5 | **`ml_logreg`** *(Strict OOS Logistic Regression)* | 100 | 0.21380 | 1.05415 | 0.63139 | 48.00% |

> **Why RPS ↓ matters more than Accuracy:** Ranked Probability Score (Constantinou & Fenton, 2012) rewards well-calibrated uncertainty and respects the ordinal nature of football (`Home — Draw — Away`). By anchoring on ML/market priors and applying deterministic ±8% anti-overconfidence guardrails, the MCP agent absorbs major upsets (e.g., Man City's late-2024 slump) far better than uncalibrated baselines. Explore the **12 → 50 → 100 match convergence** live in the **Cohort Insights** tab of the dashboard.

---

## Road to Production on AWS

YFoot Lite runs 100% locally on DuckDB + FastMCP + Streamlit for zero-friction reproducibility. When scaling to continuous multi-league live ingestion, scheduled retraining, and multi-user production traffic, each local component maps cleanly to managed AWS services:

![YFoot — Road to Production on AWS](docs/assets/yfoot_aws_road_to_deployment.jpg)

### Local Prototype → AWS Production Service Mapping

| Layer | YFoot Lite (Local) | AWS Production Service | Production Role |
| :--- | :--- | :--- | :--- |
| **Orchestration** | `Makefile` / CLI | **Amazon EventBridge** + **Step Functions** | Scheduled pre-match ingestion & post-match settlement triggers |
| **ETL & Data Lake** | `etl/pipeline.py` + local Parquet | **AWS Lambda / AWS Glue** + **Amazon S3** | Medallion Bronze / Silver / Gold Parquet lakehouse |
| **Analytical SQL** | Local DuckDB (`yfoot_lite.duckdb`) | **Amazon Athena** (or DuckDB on S3) | Serverless SQL queries over partitioned Gold feature marts |
| **ML & MLOps** | `ml/modeling_v2.py` + `joblib` | **Amazon SageMaker** + **Model Registry** | Automated walk-forward retraining, calibration & versioned artifacts in S3 |
| **MCP Tool Server** | `mcp_server/server.py` (`--http`) | **Amazon ECS Fargate** (behind ALB) | Auto-scaled Streamable HTTP FastMCP 3.x microservice |
| **LLM & Guardrails** | Gemini / Ollama / Harness LLM | **Amazon Bedrock** + **Bedrock Guardrails** | Managed foundation models with IAM auth & deterministic safety policies |
| **Eval Ledger** | `yfoot_eval_ledger.duckdb` | **Amazon RDS PostgreSQL** / **DynamoDB** | ACID concurrent writes for live forecasts & automated post-match settlement |
| **Frontend & Security** | Local Streamlit | **AWS App Runner / ECS** + **CloudFront** + **Secrets Manager** + **CloudWatch** | HTTPS edge delivery, zero-secret env injection & structured observability |

### Phased Cloud Rollout
1. **Phase 1 — Serverless Data & Settlement:** Move Bronze/Silver/Gold Parquet to S3 and schedule `agents/results_settler.py` on EventBridge + Lambda to settle live Premier League fixtures every weekend.
2. **Phase 2 — Containerized MCP & UI:** Package `mcp_server/server.py --http` and `app/dashboard_live_v2.py` as lightweight Docker containers on ECS Fargate / App Runner with RDS PostgreSQL backing the Eval Ledger.
3. **Phase 3 — Managed MLOps & Bedrock:** Automate monthly walk-forward retraining & calibration drift alerts in SageMaker Pipelines and route live agent synthesis through Amazon Bedrock.

---

## Quickstart

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` to enable Gemini synthesis (`GEMINI_API_KEY`), live Tavily web intel (`TAVILY_API_KEY`), or live results (`FOOTBALL_DATA_API_KEY`). **No API keys are required** — ETL, ML training, FastMCP, the AI Agent Studio, tests, and the Streamlit dashboard all run 100% locally.

### 2. Build the DuckDB Warehouse & Train Calibrated Models (~4 seconds)

```bash
make setup
```

### 3. Launch the Interactive Dashboard, CLI Agent, or Results Settler

```bash
# Streamlit Live v2 OS (AI Agent Studio, Arena Leaderboard, Cohort 12/50/100, Graph Explorer)
make app

# CLI Demo Agent (MCP tool-calling + Guardrails + Grounded Brief)
python -m agents.demo_agent "Arsenal" "Liverpool" --log

# Automated Results-Settlement Agent (settles open predictions & prints Leaderboard)
python -m agents.results_settler
```

### 4. Run the FastMCP Server & Automated Test Suite

```bash
make mcp        # stdio transport (for Antigravity / Claude Desktop / Cursor)
make mcp-http   # Streamable HTTP on http://127.0.0.1:8765/mcp
make test       # pytest suite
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
