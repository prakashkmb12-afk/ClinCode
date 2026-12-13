# ClinCode
Clinical Documentation Intelligence & Medical Coding Automation

ClinCode is an evidence-linked clinical-coding engineering project. M1 establishes
its repository, infrastructure, versioned terminology/data workflow, PostgreSQL
schema, synthetic demo records, and framework-free coding-rule library. Every
future suggestion is intended to link to source evidence and remain reviewable by
an authorized human coder.

> **M1 is a development scaffold, not a clinical product.** It does not process
> live patient charts, provide coding advice, train a model, or automatically
> submit claims. The seed records are synthetic. Do not commit PHI, credentials,
> licensed data, or restricted corpora to Git or an unapproved DVC remote.

## M1 Baseline
Five application folders are scaffolded: document intake, NLP extraction, code
suggestion, validation, and coder API. M1 Compose starts PostgreSQL, Qdrant,
MinIO, Redis, and MLflow, plus a one-shot MinIO bucket initializer. Application
containers and model logic are implemented in later milestones.

```text
note/PDF (future intake)
  -> MinIO object + PostgreSQL encounter/note metadata
  -> section and evidence offsets -> concept_spans (M2+)
  -> terminology/retrieval -> Qdrant + code_suggestions (M3+)
  -> deterministic rules -> validation_findings
  -> human coder workflow -> coder_decisions / audit_log (later)
```

## Milestones
| Milestone | Main Outcome |
| :--- | :--- |
| **M1** | Repository, infrastructure, schema, terminology/data foundation, domain tests |
| **M2** | Clinical NER, assertion classification, normalization, span alignment |
| **M3** | ICD-10-CM retrieval, reranking, hierarchy and deterministic coding rules |
| **M4** | Calibration, confidence bands, checkpointed worker pipeline |
| **M5** | Coder review console, feedback, grounded explanations, investigation workflow |
| **M6** | End-to-end evaluation gates, security hardening, monitoring, QA and export |

## Windows Quick Start
1. Install Git for Windows, Python 3.11, and Docker Desktop (Linux containers).
2. Copy `.env.example` to `.env` and keep `.env` untracked.
3. Create/activate `.venv` and install `requirements-dev.txt`.
4. Start infrastructure: `docker compose -p clincode up -d`.
5. Apply the schema if needed:
   `docker compose -p clincode exec -T postgres sh -ec 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/01_init.sql'`
6. Seed synthetic fixtures: `python scripts/seed_db.py`.
7. Verify: `python scripts/verify_m1.py`.

The root `Makefile` provides equivalent convenience targets where GNU Make is
installed. PowerShell equivalents are in the implementation guide.

## Repository Map
* `services/` — five scaffolded M1 application components
* `libs/clincode_domain/` — framework-free ICD/CPT structure checks and demo rules
* `scripts/` — schema, normalized terminology loader, data staging, seed, verification
* `config/` — development defaults for coding rules and section headers
* `data/` — placeholders and DVC-managed permitted data; raw note files are ignored
* `docs/adr/` — evidence-span and terminology-as-data decisions
* `tests/` — unit tests; the domain tests can run without Docker

## Technology
Python 3.11, PostgreSQL 16, Qdrant, MinIO, Redis, MLflow, Docker Compose, Git,
pytest, and optional DVC. The six CPT sample rows mirror the supplied M1 blueprint;
they are incomplete, non-authoritative examples and require an applicable license before
redistribution or any billing-related use.

## Development Safety
Use only synthetic or specifically authorized data. Verify `.gitignore`, review
`git status` before every commit, and keep secrets out of Git. DVC versions files
but does not itself make data private, encrypted, de-identified, or compliant.

## License
Choose a repository license only after checking data/code dependencies and
third-party terms. A project license does not grant rights to CPT or restricted
clinical corpora.