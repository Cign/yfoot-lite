# YFoot Lite — Sports Analytics, Calibrated ML & Agentic AI (Live v2)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![DuckDB](https://img.shields.io/badge/Warehouse-DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org)
[![FastMCP](https://img.shields.io/badge/MCP-FastMCP%203.x-111111)](https://github.com/jlowin/fastmcp)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![CI](https://img.shields.io/badge/Tests-Pytest%20%2B%20AppTest-22C55E)](#engineering-disciplines-demonstrated)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **From raw Bronze Parquet to a DuckDB Star Schema, leak-free temporal NetworkX graphs, Temperature-calibrated walk-forward ML, and a FastMCP 3.x Agentic Arena — running locally in seconds with zero required API keys.**

![YFoot Lite Live Demo Preview](docs/assets/yfoot_demo_preview.gif)

🎬 **[Watch the full 1080p Demo Video (`docs/assets/yfoot_demo.mp4`)](docs/assets/yfoot_demo.mp4)**

---

## Engineering Disciplines Demonstrated

**YFoot Lite** is an end-to-end reference implementation of the **YFoot** Premier League forecasting and agentic intelligence platform (1,140 matches, 2022–2025). Every layer is engineered around strict temporal correctness, probabilistic calibration, and deterministic safety:

| Discipline | Concrete Implementation | Key Modules |
| :--- | :--- | :--- |
| **Data Engineering & Medallion ETL** | Bronze Parquet (~62 KB) → Silver DuckDB Star Schema (`dim_team`, `dim_date`, `dim_stadium`, `fact_match`) → Gold Feature Store (`mart_match_features`) with automated integrity & zero-null assertions | [`etl/pipeline.py`](etl/pipeline.py) |
| **Temporal Graph Engineering** | Rolling 365-day time-decayed directed NetworkX graph built strictly on `date < match_date` across 102 snapshots; prestige flows `Loser → Winner` so PageRank captures schedule strength | [`etl/graph_features.py`](etl/graph_features.py) |
| **Data Science & Calibration** | Chronological 60/15/25 walk-forward split (zero random-split leakage), LightGBM + Logistic Regression ensemble, post-hoc Temperature Scaling, RPS, Log-Loss, Brier, ECE & power-devigged market baseline | [`ml/modeling_v2.py`](ml/modeling_v2.py) |
| **Agentic AI & MCP Architecture** | FastMCP 3.x server (`stdio` + Streamable HTTP) exposing **13 structured tools**, schema resource, blind-eval prompt, zero-key live intel (Google News RSS + ESPN PL API), deterministic guardrails (`EntitySanitizer`, `InjurySignalDetector`, `ConfidenceAnchor ±8%`) & automated **Results-Settlement Agent** | [`mcp_server/server.py`](mcp_server/server.py), [`agents/`](agents/) |
| **Product UI & Stateful UX** | 8-view Streamlit 1.68 workspace: **Match Predictor (5-system comparator)**, **Live PL Pulse** (Attack-vs-Defense tactical map & news stream), **Interactive Temporal Graph**, **AI Agent Studio**, **Arena Leaderboard**, **Cohort Insights (12/50/100)**, `@st.fragment` **What-If Lab**, and **CV & Ledger** | [`app/dashboard_live_v2.py`](app/dashboard_live_v2.py) |
| **Software Quality & CI** | Modular Python packaging (`pyproject.toml`), callback-driven session state machine, `@st.cache_data` caching, `pytest` unit/integration suite, Streamlit `AppTest` verification, and GitHub Actions CI | [`tests/`](tests/), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

---

## System Architecture

![YFoot Lite — End-to-End Data, ML & Agentic AI Architecture](docs/assets/yfoot_system_architecture.jpg)

---

## Head-to-Head Blind Arena: MCP Harness LLM Agent vs Calibrated ML vs Market

Rather than evaluating agents on anecdotal prompts, **YFoot Lite** enforces a strict **pre-match blind evaluation protocol**:
1. `yfoot_get_blind_fixtures` serves held-out Premier League fixtures (`2024-11-02 → 2025-01-04`) with scores stripped.
2. ML baselines run on **strictly out-of-sample models** trained prior to `2024-11-02` (eliminating in-sample leakage).
3. An MCP-connected harness LLM (`antigravity-mcp-agent`) reasons over pre-match Elo, 3/5-match form, temporal PageRank, and market priors within deterministic ±8% guardrails.
4. [`agents/results_settler.py`](agents/results_settler.py) confronts all open ledger forecasts with real scores and computes **Ranked Probability Score (RPS ↓)**, Log-Loss, Brier, and Accuracy.

### Multi-Cohort Convergence (`N = 12 → 50 → 100` Blind Matches, 500 Settled Forecasts)

| Predictor | N = 12 (RPS ↓ / Acc) | N = 50 (RPS ↓ / Acc) | N = 100 (RPS ↓ / Acc) |
| :--- | :---: | :---: | :---: |
| **`antigravity-mcp-agent`** *(Harness LLM via MCP)* | `0.20215` (50.0%) | **`0.19852`** (54.0%) | **`0.20179`** (50.0%) |
| **`ml_lgbm_calibrated`** *(Strict OOS LightGBM)* | **`0.18455`** (58.3%) | `0.21359` (48.0%) | `0.20918` (49.0%) |
| **`ml_ensemble_calibrated`** *(Strict OOS Ensemble)* | `0.19634` (50.0%) | `0.21123` (50.0%) | `0.21129` (49.0%) |
| **`market_devigged`** *(Bookmaker Reference)* | `0.21620` (58.3%) | `0.20932` (54.0%) | `0.21143` (49.0%) |
| **`ml_logreg`** *(Strict OOS Logistic Regression)* | `0.21132` (41.7%) | `0.21104` (50.0%) | `0.21380` (48.0%) |

> **Key Takeaway:** At `N = 12`, small-sample variance rewards aggressive point accuracy. As sample size scales to `N = 50` and `N = 100`, **calibration discipline dominates**: anchoring on quantitative priors and tempering overconfident extremes yields a consistent **−0.00964 RPS** advantage over devigged bookmaker odds.

---

## Interactive Dashboard Views (Streamlit 1.68+)

1. **Match predictor** — Pick any two clubs or 1-click load upcoming live Premier League fixtures (ESPN Scoreboard); compare **all 5 predictors** side-by-side in a 100% stacked 1X2 chart, progress-bar probability table, live PL Tale of the Tape, and guarded news headlines.
2. **Live PL pulse** — Dynamic **Attack (GF) vs Defense (GA inverted)** tactical quadrant map (`Elite`, `High-tempo`, `Pragmatic`, `Danger zone`), filterable live 20-club table, 1-click fixture launcher, and injury-tagged news stream.
3. **Temporal graph** — Interactive NetworkX match dominance explorer (`90d / 180d / 365d / 730d` windows, `Ranked circle / Kamada-Kawai / Spring` layouts, edge weight filter, directional `Winner → Loser` arrows, `#1 Liverpool · #2 Man City · #3 Arsenal` PageRank rankings, and **PageRank vs Elo efficiency scatter**).
4. **AI Agent studio** — Conversational MCP interface with live `st.status` tool-call tracing, guardrails audit, and copy-paste `mcp_config.json` for external harnesses (Antigravity, Claude Desktop, Cursor).
5. **Arena leaderboard & Cohort insights** — Live rankings, zoomed RPS comparisons, cumulative RPS trajectories across `N=12` and `N=50` regimes, and match-by-match audit trail.
6. **What-if lab & CV ledger** — `@st.fragment` counterfactual Elo/Form/PageRank simulator + walk-forward CV report & isolated DuckDB Eval Ledger.

---

## Road to Production on AWS

YFoot Lite runs 100% locally on DuckDB + FastMCP + Streamlit for instant reproducibility. Scaling to continuous multi-league ingestion, scheduled retraining, and multi-tenant cloud traffic maps directly to managed AWS services:

![YFoot — Road to Production on AWS](docs/assets/yfoot_aws_road_to_deployment.jpg)

| Layer | YFoot Lite (Local) | AWS Production Service | Production Responsibility |
| :--- | :--- | :--- | :--- |
| **Orchestration** | `Makefile` / CLI | **Amazon EventBridge** + **Step Functions** | Scheduled pre-match ingestion & post-match settlement triggers |
| **ETL & Lakehouse** | `etl/pipeline.py` + Parquet | **AWS Lambda / AWS Glue** + **Amazon S3** | Partitioned Bronze / Silver / Gold Parquet lakehouse |
| **Analytical SQL** | Local DuckDB (`yfoot_lite.duckdb`) | **Amazon Athena** (or DuckDB over S3) | Serverless SQL queries across Gold feature marts |
| **MLOps & Calibration** | `ml/modeling_v2.py` + `joblib` | **Amazon SageMaker** + **Model Registry** | Automated walk-forward retraining, calibration & versioned artifacts |
| **MCP Microservice** | `mcp_server/server.py --http` | **Amazon ECS Fargate** (behind ALB) | Auto-scaled Streamable HTTP FastMCP 3.x tool server |
| **LLM & Safety** | Gemini / Ollama / Harness LLM | **Amazon Bedrock** + **Bedrock Guardrails** | Managed foundation models with IAM auth & policy guardrails |
| **Eval Ledger** | `yfoot_eval_ledger.duckdb` | **Amazon RDS PostgreSQL** / **DynamoDB** | ACID concurrent writes for live forecasts & automated settlement |
| **Frontend & Ops** | Local Streamlit | **AWS App Runner** + **CloudFront** + **Secrets Manager** + **CloudWatch** | Edge TLS delivery, secret injection & structured observability |

---

## Quickstart

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` to enable Gemini synthesis (`GEMINI_API_KEY`), Tavily web search (`TAVILY_API_KEY`), or live results (`FOOTBALL_DATA_API_KEY`). **No API keys are required** — live news/standings (Google News RSS + ESPN API), ETL, ML training, FastMCP, tests, and the Streamlit dashboard work out of the box.

### 2. Build the DuckDB Warehouse & Train Calibrated Models (~4 seconds)

```bash
make setup
```

### 3. Launch the Dashboard, CLI Agent, or Results Settler

```bash
make app                                         # 8-view Streamlit Live v2 dashboard
python -m agents.demo_agent "Arsenal" "Chelsea"  # CLI MCP agent with live intel & guardrails
python -m agents.results_settler                 # Settle open predictions & print Leaderboard
```

### 4. Run the FastMCP Server & Test Suite

```bash
make mcp        # stdio transport (for Antigravity / Claude Desktop / Cursor)
make mcp-http   # Streamable HTTP on http://127.0.0.1:8765/mcp
make test       # pytest unit & integration suite
```

---

## Beyond YFoot Lite — Private R&D & Full Platform

This repository is intentionally scoped as a lightweight, self-contained showcase. The full internal **YFoot** research platform extends this foundation with:
- **Mixture-of-Experts (MoE) & LangGraph Orchestration** across specialized statistical, market, and qualitative experts with local Apple Silicon MLX / Ollama inference.
- **Match-Centric Graph Neural Networks (R-GCN)** and **Discriminative Autoencoders** over 9,410+ matches.
- **Closed-Loop Calibration Drift & Policy Refinement** driven by continuous post-match ledger resolution.

---

## License

Released under the [MIT License](LICENSE).
