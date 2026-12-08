API_PORT ?= 8000
UV ?= uv

.PHONY: help setup infra migrate api worker temporal temporal-show temporal-worker lint eval

help:
	@echo "make infra           - поднять PostgreSQL и Temporal (с UI на :8233)"
	@echo "make setup           - установить зависимости из uv.lock и применить миграции"
	@echo "make temporal        - то же, что make infra"
	@echo "make temporal-show ID=card-abc123 - история workflow (temporal CLI из docker)"
	@echo "make migrate         - применить SQL-миграции"
	@echo "make lint            - запустить Ruff"
	@echo "make eval            - оценить карточки (EVAL_ARGS='--all --output full.json' для полного набора)"
	@echo "make api             - FastAPI на :8000"
	@echo "make worker          - то же, что make temporal-worker"
	@echo "make temporal-worker - temporal-воркер (workflow + activities)"

setup:
	$(UV) sync --frozen
	$(UV) run --no-sync python -m app.core.migrate

infra: temporal

temporal:
	docker compose up -d --wait temporal temporal-ui temporal-admin-tools

migrate:
	python -m app.core.migrate

lint:
	ruff check app tests evals

eval:
	python -m evals.run $(EVAL_ARGS)

temporal-show:
	docker compose exec temporal-admin-tools temporal workflow show --workflow-id $(ID)

api:
	uvicorn app.main:app --reload --port $(API_PORT)

worker: temporal-worker

temporal-worker:
	python -m app.temporal_worker
