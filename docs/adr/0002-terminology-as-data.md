# ADR-0002: Terminology lives in versioned data, not hard-coded application code

**Status:** Accepted  
**Date:** 2026-12-13

## Context
ICD-10-CM and other code sets are released on schedules and have licensing and
versioning requirements. Hard-coded lists become stale and make historical
reproduction difficult.

## Decision
Store release metadata in `code_sets`, entries in `codes`, and relationships in
`code_relations`. Record the selected `code_set_id` on each suggestion/final code.
Load only an authorized, validated release. The M1 seed is a synthetic test subset,
not a substitute for an official release.

## Consequences
* A release update is a reviewed data-ingestion operation rather than a source-code edit.
* Historical results can refer to the release used at the time.
* Each source file must retain its provenance, license/DUA, and checksum in an
  appropriate controlled location.
* CPT data must not be redistributed without appropriate rights.