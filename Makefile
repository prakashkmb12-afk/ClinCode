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

# --- M2 targets ---
# .RECIPEPREFIX applies only to rules written after it, so M1's tab-indented rules keep working.
.RECIPEPREFIX = >
PY ?= python
M2_PATH := PYTHONPATH=ml/src:services/pipeline/src:.
GOLD ?= data/annotation/gold.jsonl
TRAIN ?= data/annotation/train.jsonl

gold-check:
> $(M2_PATH) $(PY) -m clincode_ml.data.gold $(GOLD) $(TRAIN)

migrate:
> $(M2_PATH) alembic upgrade head

train-ner:
> dvc repro train_ner export_ner

train-assertion:
> dvc repro train_assertion export_assertion

eval-ner:
> $(M2_PATH) $(PY) -m clincode_ml.evaluation.eval_ner $(GOLD)

eval-assertion:
> $(M2_PATH) $(PY) -m clincode_ml.evaluation.eval_assertion $(GOLD)

run-chart:
> $(M2_PATH) $(PY) -m clincode_pipeline.run_chart $(DOC)

test-m2:
> $(M2_PATH) pytest -q tests/m2/unit

test-m2-int:
> $(M2_PATH) pytest -q tests/m2/integration

verify-m2:
> $(M2_PATH) $(PY) scripts/verify_m2.py

m2: gold-check test-m2 test-m2-int eval-ner eval-assertion verify-m2

.PHONY: gold-check migrate train-ner train-assertion eval-ner \
        eval-assertion run-chart test-m2 test-m2-int verify-m2 m2
# --- M2 targets ---
# .RECIPEPREFIX applies only to rules written after it, so M1's tab-indented rules keep working.
.RECIPEPREFIX = >
PY ?= python
M2_PATH := PYTHONPATH=ml/src:services/pipeline/src:.
GOLD ?= data/annotation/gold.jsonl
TRAIN ?= data/annotation/train.jsonl

gold-check:
> $(M2_PATH) $(PY) -m clincode_ml.data.gold $(GOLD) $(TRAIN)

migrate:
> $(M2_PATH) alembic upgrade head

train-ner:
> dvc repro train_ner export_ner

train-assertion:
> dvc repro train_assertion export_assertion

eval-ner:
> $(M2_PATH) $(PY) -m clincode_ml.evaluation.eval_ner $(GOLD)

eval-assertion:
> $(M2_PATH) $(PY) -m clincode_ml.evaluation.eval_assertion $(GOLD)

run-chart:
> $(M2_PATH) $(PY) -m clincode_pipeline.run_chart $(DOC)

test-m2:
> $(M2_PATH) pytest -q tests/m2/unit

test-m2-int:
> $(M2_PATH) pytest -q tests/m2/integration

verify-m2:
> $(M2_PATH) $(PY) scripts/verify_m2.py

m2: gold-check test-m2 test-m2-int eval-ner eval-assertion verify-m2

.PHONY: gold-check migrate train-ner train-assertion eval-ner \
        eval-assertion run-chart test-m2 test-m2-int verify-m2 m2
