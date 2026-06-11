# Reproducible pipeline. `make all` rebuilds every artifact from the raw CSV.
PY := .venv/bin/python

.PHONY: help setup dataset graph phase1 audit viz phase2 embed model gnn explain \
        phase3 route impact memo phase45 geo pdf extras eda notebooks dashboard \
        test clean all

help:
	@echo "make setup     - create venv + install deps"
	@echo "make phase1    - clean data + build corridor graph"
	@echo "make phase2    - bottleneck audit + visualizations"
	@echo "make phase3    - node2vec + baseline-vs-graph ETA benchmark"
	@echo "make phase45   - FTL/Carting framework + impact + strategy memo"
	@echo "make extras    - geographic map + PDF memo"
	@echo "make eda       - execute the EDA notebook"
	@echo "make all       - run the entire pipeline end to end + tests"
	@echo "make dashboard - launch the Streamlit dashboard"
	@echo "make serve     - launch the FastAPI prediction API (port 8000)"
	@echo "make docker    - build the API container image"
	@echo "make test      - run pytest (incl. leakage guard)"
	@echo "make clean     - remove generated data artifacts"

setup:
	python3 -m venv .venv && $(PY) -m pip install -U pip -q && $(PY) -m pip install -r requirements.txt -q

# ---- Phase 1: data + graph ----
dataset:
	$(PY) -m src.pipeline.build_dataset
graph:
	$(PY) -m src.graph.build_graph
phase1: dataset graph

# ---- Phase 2: audit + viz ----
audit:
	$(PY) -m src.graph.audit
viz:
	$(PY) -m src.viz.network_viz
phase2: audit viz

# ---- Phase 3: graph-enhanced ETA model ----
embed:
	$(PY) -m src.models.node2vec_embed
model:
	$(PY) -m src.models.train_eta
gnn:
	$(PY) -m src.models.graphsage
explain:
	$(PY) -m src.models.explain
phase3: embed model gnn explain

# ---- Phase 4 + 5: decision framework, impact, memo ----
route:
	$(PY) -m src.decision.route_choice
impact:
	$(PY) -m src.decision.impact
memo:
	$(PY) -m src.reporting.generate_memo
phase45: route impact memo

# ---- Extras: geographic map, PDF memo, executed EDA notebook ----
geo:
	$(PY) -m src.viz.geo_map
pdf:
	$(PY) -m src.reporting.export_pdf
eda:
	$(PY) -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (delhivery)"
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb --ExecutePreprocessor.timeout=180
notebooks:
	$(PY) -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (delhivery)"
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb --ExecutePreprocessor.timeout=180
extras: geo pdf

dashboard:
	$(PY) -m streamlit run dashboard/app.py

serve:
	$(PY) -m uvicorn api.serve:app --host 0.0.0.0 --port 8000

docker:
	docker build -t delhivery-eta-api .

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/interim/* data/processed/* reports/figures/*

all: phase1 phase2 phase3 phase45 extras notebooks test
	@echo "==== PIPELINE COMPLETE — see reports/strategy_memo.pdf ===="
