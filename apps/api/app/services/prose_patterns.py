"""Shared prose-defect patterns: passive voice, weak openers, first-person
leakage, point labels, and the first-word helper that reads them.

Both `ats_check.py` (the PDF-export quality checks) and `fluency_grader.py`
(the deterministic half of the 0-5 fluency grade) need to recognise the same
handful of English defects, and both must recognise them identically — a
passive-voice regex that drifted between the two would mean the same résumé
point reads as clean to one checker and flawed to the other. Rather than
either module re-deriving its own copy, or one importing the other, both
import these five names from here.

This module is a leaf on purpose: stdlib only, no `app.*` imports. `ats_check`
pulls in `app.services.pdf` (and, through it, the WeasyPrint renderer) for
its own unrelated work; `fluency_grader` is meant to be imported from
`tailoring.py`'s hot path, which must NOT drag the PDF renderer in just to
get a regex. Keeping these patterns here, with no import chain to either
module's heavier dependencies, is what makes that possible.
"""
import re

# Openers that say someone was near the work rather than what they did.
_WEAK_OPENERS = frozenset({
    "helped", "assisted", "worked", "participated", "involved", "handled",
    "did", "made", "got", "was", "were", "am", "is", "responsible", "tasked",
    "duties", "various", "tried", "attempted",
})
# "was developed", "were migrated", "is maintained": the doer drops out.
_PASSIVE = re.compile(
    r"\b(?:was|were|been|being|is|are|got)\s+(?:\w+ly\s+)?"
    r"(?!(?:responsible|involved|based|able|tasked|required|expected|located|interested|skilled|experienced)\b)"
    r"(\w+ed|built|done|made|run|given|taken|written|shown|chosen|sent|held|kept)\b",
    re.I,
)
_FIRST_PERSON = re.compile(r"(?<![\w.])I(?![\w.])|(?i:\b(?:me|my|mine|myself)\b)")

# A label in front of a point: one to three capitalised words and a colon.
_POINT_LABEL = re.compile(r"^\s*[A-Z][A-Za-z&/]*(?:\s+[A-Za-z&/]+){0,2}\s*:\s+(?=\S)")


def _first_word(text: str) -> str:
    words = text.split()
    return re.sub(r"[^a-z]", "", words[0].lower()) if words else ""
