# ClinCode annotation guidelines (M2)

Annotate de-identified text (`documents.deid_text`). Spans start and end on word
boundaries and never include surrounding spaces or punctuation.

## Entity labels
| Label | Annotate | Examples |
| :--- | :--- | :--- |
| condition | diseases, symptoms, findings | heart failure; chest pain; sepsis |
| procedure | procedures and tests | echocardiogram; chest x-ray; appendectomy |
| medication | drugs (name only, not dose) | metformin; lisinopril |
| anatomy | body sites | left lung; heart |

## Assertion (every entity gets exactly one)
| Value | Meaning | Cue examples | Trap |
| :--- | :--- | :--- | :--- |
| present | true for this patient now | "admitted for X" | "no improvement in X" is PRESENT |
| absent | negated | "denies X", "no evidence of X", "X ruled out" | |
| possible | uncertain | "possible X", "cannot rule out X" | |
| conditional | only under a condition | "X when climbing stairs" | |
| historical | past, not current | "history of X", "prior X" | |
| family | someone else | "mother with X", "family history of X" | |

## Mapping from n2c2/i2b2 2010 (Decision D2)
problem -> condition; test -> procedure; treatment -> medication OR procedure (decide by hand);
anatomy is not in i2b2 - annotate yourself. Assertion: hypothetical -> possible;
associated_with_someone_else -> family; historical is not in i2b2 - annotate yourself.
Never commit i2b2/n2c2 text to the repository (data use agreement).

## Gold set
At least 50 documents and at least 30 examples of every assertion value. Run
`make gold-check` after every export - the val/test split is a hash of `document_id`.
