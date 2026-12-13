.PHONY: up down ps logs db-init seed data terminology verify test reset

COMPOSE := docker compose -p clincode

up:
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

ps:
	$(COMPOSE) ps -a

logs:
	$(COMPOSE) logs -f --tail=100

db-init:
	$(COMPOSE) exec -T postgres sh -ec 'psql -v ON_ERROR_STOP=1 -U "$$POSTGRES_USER" -d "$$POSTGRES_DB" -f /docker-entrypoint-initdb.d/01_init.sql'

seed:
	python scripts/seed_db.py

data:
	python scripts/download_datasets.py

terminology:
	python scripts/load_terminology.py

verify:
	python scripts/verify_m1.py

test:
	python -m pytest tests/ -v

# DESTRUCTIVE: removes all Compose volumes, including local database/object-store data.
reset:
	$(COMPOSE) down -v