BACKEND_DIR := backend
FRONTEND_DIR := frontend
VENV_PYTHON := $(BACKEND_DIR)/.venv/bin/python

.PHONY: backend-install frontend-install backend-test frontend-build backend-dev frontend-dev services-up services-down alembic-upgrade

backend-install:
	cd $(BACKEND_DIR) && python3 -m venv .venv && .venv/bin/python -m pip install -e '.[dev]'

frontend-install:
	cd $(FRONTEND_DIR) && npm install

backend-test:
	cd $(BACKEND_DIR) && .venv/bin/pytest -q

frontend-build:
	cd $(FRONTEND_DIR) && npm run build

backend-dev:
	cd $(BACKEND_DIR) && .venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

frontend-dev:
	cd $(FRONTEND_DIR) && npm run dev -- --host 0.0.0.0 --port 5173

services-up:
	docker compose up -d postgres redis minio

services-down:
	docker compose down

alembic-upgrade:
	cd $(BACKEND_DIR) && .venv/bin/alembic upgrade head

