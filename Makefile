.PHONY: setup etl train app agent mcp mcp-http test clean

PYTHON ?= python3

setup: etl train
	@echo "YFoot Lite is ready! Launch with: make app"

etl:
	$(PYTHON) -m etl.pipeline

train:
	$(PYTHON) -m ml.modeling_v2

app:
	streamlit run app/dashboard_live_v2.py

agent:
	$(PYTHON) -m agents.demo_agent "Arsenal" "Liverpool" --log

mcp:
	$(PYTHON) -m mcp_server.server

mcp-http:
	$(PYTHON) -m mcp_server.server --http --port 8765

test:
	pytest -v

clean:
	rm -f yfoot_lite.duckdb yfoot_eval_ledger.duckdb models_v2/yfoot_lite_bundle.joblib
	rm -rf .pytest_cache __pycache__ */__pycache__
