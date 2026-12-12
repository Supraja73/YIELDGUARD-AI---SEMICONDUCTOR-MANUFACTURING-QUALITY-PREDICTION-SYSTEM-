# Convenience wrappers around the documented commands. Run from the repository root.
PY = backend/.venv/bin/python

.PHONY: htpasswd setup data train promote report test test-backend test-frontend db-migrate api web docker-up docker-train

htpasswd:             ## create the nginx basic-auth file: make htpasswd USER=admin
	./deploy/make-htpasswd.sh $(USER)

setup:                ## create the backend venv and install the frontend
	cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
	cd frontend && npm ci

data:                 ## download SECOM from UCI (add ARGS=--allow-mirror if UCI is unreachable)
	cd backend && .venv/bin/python -m yieldguard_ml data download $(ARGS)

train:                ## train, compare, select, evaluate once on the hold-out set, write artifacts
	cd backend && .venv/bin/python -m yieldguard_ml train

promote:              ## make a validated version active: make promote VERSION=secom-rf-xxxxxxxx
	cd backend && .venv/bin/python -m yieldguard_ml promote $(VERSION)

report:               ## write docs/RESULTS.md from the saved artifacts
	cd backend && .venv/bin/python -m yieldguard_ml report-md --out ../docs/RESULTS.md

db-migrate:           ## needs DATABASE_URL
	cd backend && .venv/bin/alembic upgrade head

api:                  ## needs DATABASE_URL
	cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000

web:
	cd frontend && npm run dev

test: test-backend test-frontend

test-backend:         ## PostgreSQL tests need TEST_DATABASE_URL (see docs/DEPLOYMENT.md)
	cd backend && .venv/bin/python -m pytest

test-frontend:
	cd frontend && npm test && npm run build

docker-up:
	docker compose up --build

docker-train:
	docker compose --profile train run --rm trainer
