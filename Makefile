.PHONY: help infra migrate api worker temporal temporal-show temporal-worker lint

help:
	@echo "make infra           - поднять PostgreSQL и Temporal (с UI на :8233)"
	@echo "make temporal        - то же, что make infra"
	@echo "make temporal-show ID=card-abc123 - история workflow (temporal CLI из docker)"
	@echo "make migrate         - применить SQL-миграции"
	@echo "make lint            - запустить Ruff"
	@echo "make api             - FastAPI на :8000"
	@echo "make worker          - то же, что make temporal-worker"
	@echo "make temporal-worker - temporal-воркер (workflow + activities)"

infra: temporal

temporal:
	docker compose up -d --wait temporal temporal-ui temporal-admin-tools

migrate:
	python -m app.core.migrate

lint:
	ruff check app tests

temporal-show:
	docker compose exec temporal-admin-tools temporal workflow show --workflow-id $(ID)

api:
	uvicorn app.main:app --reload --port 8000

worker: temporal-worker

temporal-worker:
	python -m app.temporal_worker
