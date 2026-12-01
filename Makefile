.PHONY: help infra migrate api worker temporal temporal-show temporal-worker lint

help:
	@echo "make infra           - поднять postgres + rabbitmq (docker compose)"
	@echo "make temporal        - добавить temporal server (:7233) + UI (:8233) + CLI"
	@echo "make temporal-show ID=card-abc123 - история workflow (temporal CLI из docker)"
	@echo "make migrate         - применить SQL-миграции"
	@echo "make lint            - запустить Ruff"
	@echo "make api             - FastAPI на :8000"
	@echo "make worker          - celery-воркер (очереди card.generate + card.critique)"
	@echo "make temporal-worker - temporal-воркер (workflow + activities)"

infra:
	docker compose up -d --wait postgres rabbitmq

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

worker:
	celery -A app.workers.celery_app worker -Q card.generate,card.critique --concurrency=1 -l info

temporal-worker:
	python -m app.temporal_worker
