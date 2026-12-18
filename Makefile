.PHONY: bundle install lint format test data train train-synthetic serve mlflow docker-build docker-run check

install:            ## Install all dependencies (runtime + training + dev) and git hooks
	uv sync --extra train --extra server --extra cpanel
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

bundle:             ## Build dist/credit-risk-cpanel.zip for cPanel "Setup Python App"
	test -f models/model.json || (echo "Train a model first: make data train" && exit 1)
	rm -rf dist/cpanel && mkdir -p dist/cpanel
	uv export --no-dev --no-hashes --no-emit-project --extra cpanel --format requirements-txt -o dist/cpanel/requirements.txt
	cp -r src models passenger_wsgi.py dist/cpanel/
	find dist/cpanel -name __pycache__ -prune -exec rm -rf {} +
	cd dist/cpanel && rm -f ../credit-risk-cpanel.zip && zip -qr ../credit-risk-cpanel.zip .
	@echo "Built dist/credit-risk-cpanel.zip"

