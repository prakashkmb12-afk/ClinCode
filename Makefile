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

# M3 targets: RECIPEPREFIX applies only to rules written after it so M1/M2 tab rules keep working.
.RECIPEPREFIX := >
PY ?= python
M3_PATH := PYTHONPATH=ml/src:services/pipeline/src:.
GOLD_CODES ?= data/annotation/gold_codes.jsonl

gold-codes-check:
> $(M3_PATH) $(PY) -m clincode_ml.evaluation.gold_pairs $(GOLD_CODES)

prepare-icd10:
> dvc repro prepare_icd10

build-index:
> dvc repro build_index

train-reranker:
> dvc repro train_reranker

eval-retrieval:
> $(M3_PATH) $(PY) -m clincode_ml.evaluation.eval_retrieval $(GOLD_CODES)

suggest:
> $(M3_PATH) $(PY) -m clincode_pipeline.suggest_chart $(DOC)

migrate-m3:
> $(M3_PATH) alembic upgrade head

test-m3:
> $(M3_PATH) $(PY) -m pytest -q tests/m3/unit

test-m3-int:
> $(M3_PATH) $(PY) -m pytest -q tests/m3/integration

verify-m3:
> $(M3_PATH) $(PY) scripts/verify_m3.py

m3: gold-codes-check test-m3 build-index train-reranker eval-retrieval test-m3-int verify-m3

.PHONY: gold-codes-check prepare-icd10 build-index train-reranker eval-retrieval suggest migrate-m3 test-m3 test-m3-int verify-m3 m3
