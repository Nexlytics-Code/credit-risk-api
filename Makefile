.PHONY: site up down logs charts install lint format test data train train-synthetic serve mlflow docker-build docker-run check

install:            ## Install all dependencies (runtime + training + dev) and git hooks
	uv sync --extra train --extra server
	uv run pre-commit install

lint:               ## Check code style
	uv run ruff check .
	uv run ruff format --check .

format:             ## Auto-fix code style
	uv run ruff check --fix .
	uv run ruff format .

test:               ## Run tests with coverage
	uv run pytest --cov=credit_risk --cov-report=term-missing

data:               ## Download the UCI dataset and write data/processed/credit.csv
	uv run python -m credit_risk.data

train:              ## Train on the real dataset
	uv run python -m credit_risk.train

charts:             ## Redraw the README chart images from models/report.json
	uv run python -m credit_risk.charts

train-synthetic:    ## Train on generated data (smoke tests)
	uv run python -m credit_risk.train --synthetic

serve:              ## Run the API locally with auto-reload
	uv run uvicorn credit_risk.api:app --reload

mlflow:             ## Open the MLflow experiment tracking UI on :5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

docker-build:       ## Build the API image (needs a trained model in models/)
	docker build -t credit-risk-api .

docker-run:         ## Run the API image on :8000
	docker run --rm -p 8000:8000 credit-risk-api

check: lint test    ## Everything CI runs before building

up:                 ## Run the API on this PC in Docker (restarts on reboot), on 127.0.0.1:8000
	docker compose up -d --build

down:               ## Stop the API container
	docker compose down

logs:               ## Follow the API container's logs
	docker compose logs -f

# Public URL of the API (Tailscale Funnel on this PC). Override: make site API_URL=https://...
API_URL ?= https://srv-diag.tailfab441.ts.net/
SITE_TAR = credit-risk-site-$(shell date +%F).tar.gz

site:               ## Build the static demo page for credit.dckennedy.co.za (Elitehost) as a .tar.gz
	rm -rf dist/site && mkdir -p dist/site
	sed 's#<meta name="api-base" content="" />#<meta name="api-base" content="$(API_URL)" />#' \
		src/credit_risk/static/index.html > dist/site/index.html
	grep -q 'content="$(API_URL)"' dist/site/index.html
	cp src/credit_risk/static/favicon.ico src/credit_risk/static/logo.png models/report.json dist/site/
	cp deploy/htaccess dist/site/.htaccess
	tar -czf dist/$(SITE_TAR) -C dist/site .
	@echo "Built dist/$(SITE_TAR) (API: $(API_URL))"
