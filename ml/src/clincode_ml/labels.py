"""Label sets (spec FR-5, FR-6) and the mappings from the n2c2/i2b2 2010 corpus
(Decision D2). Every mapping here is also written into docs/annotation_guidelines.md.
"""

ENTITY_LABELS = ["condition", "procedure", "medication", "anatomy"]
BIO_TAGS = ["O"] + [f"{p}-{lab.upper()}" for lab in ENTITY_LABELS for p in ("B", "I")]
TAG2ID = {t: i for i, t in enumerate(BIO_TAGS)}
ID2TAG = {i: t for t, i in TAG2ID.items()}

ASSERTIONS = ["present", "absent", "possible", "conditional", "historical", "family"]
ASSERT2ID = {a: i for i, a in enumerate(ASSERTIONS)}

# i2b2 2010 -> ClinCode. None = no automatic mapping: review by hand per the guideline.
I2B2_CONCEPT = {"problem": "condition", "test": "procedure", "treatment": None}
I2B2_ASSERTION = {
    "present": "present",
    "absent": "absent",
    "possible": "possible",
    "conditional": "conditional",
    "hypothetical": "possible",
    "associated_with_someone_else": "family",
}

CODEABLE = {"present"}  # FR-8; "historical" added when configured
MIN_SUPPORT = 30        # per assertion value in the gold set
