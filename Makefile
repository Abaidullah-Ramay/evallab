# EvalLab developer commands. All targets run inside this project's uv environment.
API_HOST ?= 127.0.0.1
API_PORT ?= 8109
UI_PORT  ?= 8509

.PHONY: install seed seed-check demo api ui test lint format typecheck check calibrate eval smoke e2e clean-runtime

install:          ## create .venv with app, UI and dev dependencies from uv.lock
	uv sync --extra ui --locked

seed:             ## regenerate the synthetic dataset (deterministic)
	uv run evallab seed

seed-check:       ## verify committed dataset matches the generator byte-for-byte
	uv run evallab seed --check

demo:             ## fixture demo: baseline, regressed + improved candidates, gates (no API key)
	uv run evallab demo

api:              ## start the API on loopback
	uv run uvicorn evallab.api.app:create_app --factory --host $(API_HOST) --port $(API_PORT)

ui:               ## start the Streamlit UI (needs the API running)
	cd ui && EVALLAB_API_URL=http://$(API_HOST):$(API_PORT) uv run streamlit run app.py \
		--server.address $(API_HOST) --server.port $(UI_PORT) --server.headless true \
		--browser.gatherUsageStats false

test:             ## unit + integration tests (no network, no keys)
	uv run pytest -q

lint:
	uv run ruff check src tests ui scripts
	uv run ruff format --check src tests ui scripts

format:
	uv run ruff format src tests ui scripts
	uv run ruff check --fix src tests ui scripts

typecheck:
	uv run mypy

check: seed-check lint typecheck test   ## everything CI runs

calibrate:        ## fixture judge calibration report
	uv run evallab calibrate-judge

eval:             ## reproducible fixture evaluation -> docs/eval/ (dev + holdout, gates, calibration)
	uv run python scripts/run_evaluation.py

smoke:            ## start the API, drive a run/compare/gate over HTTP, stop it
	uv run python scripts/api_smoke.py

e2e:              ## browser smoke of API + UI using the local Google Chrome
	uv sync --extra ui --group e2e --locked
	uv run python scripts/ui_smoke.py

clean-runtime:    ## delete local runs/DB (runtime/ is git-ignored)
	rm -rf runtime
