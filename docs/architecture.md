# ClinCode M1 Architecture

## 1. Context and scope
M1 establishes storage, terminology, infrastructure and pure rule contracts. It
uses synthetic demo notes only. Structured EHR exports and OCR text may enter a
future intake path, but M1 does not yet implement OCR, de-identification, NER,
assertion classification, a production API, or claim export.

The canonical note body is immutable for a given note version. All character
offsets refer to that exact stored text. If text is normalized or corrected,
create a new version and recompute dependent offsets; never silently mutate the
text under existing spans.

## 2. M1 component responsibilities
* **document_intake**: future receipt of a note/PDF; M1 folder and image scaffold only.
* **nlp_extraction**: future sectioning, NER, assertion labels and `concept_spans`.
* **code_suggester**: future mapping of spans to versioned ICD-10-CM/CPT candidates.
* **validation_agent**: pure/deterministic rule checks and persisted findings.
* **coder_api**: future human review actions and audit trail.
* **PostgreSQL**: encounter/note metadata, note sections, terminology and coding outputs.
* **MinIO**: private document object storage; M1 creates a private bucket only.
* **Qdrant**: vector-store infrastructure for future retrieval; M1 does not build an index.
* **Redis**: future queue/cache infrastructure; no production worker is included.
* **MLflow**: future experiment tracking; M1 only provisions the service.

## 3. Data flow contract
1. Intake (future) stores the source object in MinIO and a versioned canonical note in PostgreSQL.
2. Sectionization/NLP (M2+) writes `note_sections` and `concept_spans`; offsets are into `clinical_notes.body`.
3. Retrieval/ranking (M3+) writes versioned `code_suggestions` linked to a `concept_spans` row.
4. Deterministic validation writes `validation_findings`.
5. A human coder (later API/UI) records decisions; final encounter codes and audit events are retained.

Every suggestion must reference an evidence span. A suggestion without supporting text
is not emitted as a code; it may be handled as a documentation-gap workflow in a later
milestone.

## 4. Non-functional design principles
* Do not log or commit PHI; use synthetic fixtures in M1.
* Keep secrets in environment/configuration stores, never in source.
* Preserve note-version and terminology-release provenance.
* Use parameterized SQL and auditable state changes.
* Treat model output as a suggestion; qualified human review remains the decision point.
* Separate retrieval and deterministic rules from free-form generation.

## 5. Relationship to the full vision
The full architecture adds OCR and de-identification before indexing/LLM calls,
transformer NER and assertion detection, hybrid ICD retrieval, calibrated bands,
grounded explanations, a review console, and a risk-tiered investigation team. Those
are later deliverables; M1's five folders and data contracts are a starting scaffold,
not a claim that those capabilities already exist.