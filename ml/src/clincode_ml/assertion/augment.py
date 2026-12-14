"""Templated assertion examples (training only - never added to gold val/test).
Includes pseudo-negation traps that are PRESENT ("no improvement in X"), so the model
does not learn "the word 'no' means absent".
"""
import random

CONDITIONS = [
    "heart failure",
    "chest pain",
    "diabetes",
    "pneumonia",
    "hypertension",
    "atrial fibrillation",
    "sepsis",
    "asthma",
    "chronic kidney disease",
    "pulmonary embolism",
    "stroke",
    "anemia",
    "cellulitis",
    "migraine",
]

TEMPLATES = {
    "absent": [
        "Patient denies {c}.",
        "No evidence of {c}.",
        "Negative for {c}.",
        "{C} was ruled out.",
        "Presents without {c}.",
    ],
    "family": [
        "Mother with {c}.",
        "Family history of {c}.",
        "Father had {c}.",
        "Sister was diagnosed with {c}.",
    ],
    "historical": [
        "History of {c}.",
        "Prior {c}, resolved.",
        "Past medical history significant for {c}.",
    ],
    "possible": [
        "Possible {c}.",
        "Cannot rule out {c}.",
        "Findings concerning for {c}.",
        "Suspected {c}.",
    ],
    "conditional": [
        "Reports {c} when climbing stairs.",
        "{C} occurs only with exertion.",
        "Develops {c} after large meals.",
    ],
    "present": [
        "No improvement in {c}.",
        "Not only {c} but also fatigue.",
        "Diagnosed with {c}.",
        "{C} is worsening.",
        "Admitted for {c}.",
    ],
}

SECTIONS = {
    "absent": "review of systems",
    "family": "family history",
    "historical": "past medical history",
    "possible": "assessment and plan",
    "conditional": "history of present illness",
    "present": "assessment and plan",
}


def examples(per_class: int = 200, seed: int = 13) -> list[dict]:
    """[{text, start, end, section, assertion}] with exact entity offsets."""
    rng = random.Random(seed)
    out = []
    for label, templates in TEMPLATES.items():
        for _ in range(per_class):
            t, c = rng.choice(templates), rng.choice(CONDITIONS)
            cap = t.startswith("{C}")
            surface = c[0].upper() + c[1:] if cap else c
            text = t.replace("{C}" if cap else "{c}", surface)
            start = text.index(surface)
            out.append(
                {
                    "text": text,
                    "start": start,
                    "end": start + len(surface),
                    "section": SECTIONS[label],
                    "assertion": label,
                }
            )
    rng.shuffle(out)
    return out
