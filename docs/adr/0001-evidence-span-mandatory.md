# ADR-0001: Every code suggestion must carry an evidence span

**Status:** Accepted  
**Date:** 2026-12-13

## Context
A code that cannot be traced to documentation is difficult to review and audit.
A model that predicts codes directly from the whole note may not identify the
supporting text. M1 therefore fixes an offset contract before models are added.

## Decision
The system is span-first. `code_suggestions.span_id` is a non-null foreign key to
`concept_spans`. A downstream component cannot persist a code suggestion without
linking it to a span in a versioned canonical note. A future documentation-gap
workflow is separate from a billable code suggestion.

## Consequences
* Suggestions can be reviewed against source text and later displayed with evidence jumps.
* M2+ must preserve offsets through normalization and record extractor versions.
* Some end-to-end classifiers cannot be the primary suggestion path unless they can
  produce faithful evidence spans.
* Offset stability becomes a database and test invariant, not just a UI detail.