# ICD-10-CM conventions implemented in ClinCode (M3)

Every rule below is a pure function in `ml/src/clincode_ml/retrieval/rules.py` with a
unit test using real codes. If a rule is not here, it is not implemented - the gap is
visible rather than assumed.

## 1. Code the most specific code the documentation supports

`prefer_specific()`. When a candidate is an ancestor of another candidate scored
within 0.03 of it, the ancestor is demoted by 0.10. It is demoted, not deleted: a
genuinely vague note should still let the coder pick the less specific code.

Example: E11.2 and E11.21 both returned, scores 0.90 / 0.89 -> E11.21 ranks first.

## 2. Never rank an unbillable code first

`demote_unbillable()` with `order()`. Billability is a HARD sort key, not a score
penalty: E11 at 0.95 still sorts below E11.21 at 0.60. A score penalty would be
large enough most of the time and silently wrong the rest of the time.

## 3. Excludes1 means never code both

`resolve_excludes1()`. Walking best-first, a candidate that conflicts with one
already kept is removed and the reason recorded on it. Conflicts are symmetric
(a note stated on one side applies both ways) and inherited (a note on E11
excludes everything under E11). Example: E11.21 and E10.21 cannot both appear.

## 4. Laterality, acuity and encounter refine, they never invent

`detect_modifiers()` + `modifier_bonus()`. A hint read from the mention and its
section adds at most 0.05 to a candidate whose own description contains that hint.
It breaks ties between siblings - it cannot overturn the cross-encoder.

Example: "fracture of the left radius" promotes S52.502A over S52.501A.

## 5. The order of operations is fixed

modifiers -> specificity -> billability -> Excludes1. The model sorts first and the
rules get the last word, because a model can be wrong and a convention cannot.

## 6. What is NOT in M3

Confidence calibration and the auto-accept / review / low bands: M4.

Combination-code and sequencing rules from the official guidelines, and query
decomposition for compound mentions: M5, where the guideline analyst retrieves
the governing clause rather than hard-coding it.

CPT and DRG: out of scope for the whole project (spec section 24).