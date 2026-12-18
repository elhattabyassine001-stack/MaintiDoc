"""Text normalisation shared by ingestion, lexical search and validation."""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Hyphenated manual identifiers (AL-01, DIAG-FC-01, INC-117, FIG-04, PROC-SAN-01, B03)
# plus specific product models (ME5012, ME5024, ME5084, ME412, ME424, ME484).
# Broad form-factor terms (2U12, 5U84) are left to BM25 IDF weighting.
REFERENCE = re.compile(
    r"\b(?:[A-Z]{2,6}-){1,2}[A-Z]{0,3}\d{1,4}\b"
    r"|\bB\d{2}\b"
    r"|\bME\d{3,4}\b"
)
_FIGURE_REF = re.compile(r"\b(?:figure|fig\.?)\s*(\d{1,3})\b")
_TABLE_REF = re.compile(r"\b(?:tableau|table)\s*(\d{1,3})\b")
_EVENT_REF = re.compile(r"\b(?:evenement|event|nombre\s*:)\s*(\d{1,4})\b")

STOPWORDS = frozenset(
    """a au aux avec ce ces cet cette dans de des du d en et est il elle ils la le les l leur
    ou par pas pour que qu quel quelle quels quelles qui quoi sur se sa son ses un une y ne
    faut peut on t il-y doit etre sont ont a-t-il a-t-elle comment combien pourquoi
    the and is of on to what which with does do how why a an in for are can it this that
    mean means""".split()
)


def fold(value: str) -> str:
    """Lower-case and strip accents/typographic quotes so 'contrôleur' == 'Controleur'."""
    value = value.replace("’", "'").replace("·", "'").replace("‘", "'")
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def tokens(value: str, *, drop_stopwords: bool = True) -> list[str]:
    found = _TOKEN.findall(fold(value).replace("_", " "))
    if drop_stopwords:
        found = [t for t in found if t not in STOPWORDS and len(t) > 1]
    return found


def references(value: str) -> set[str]:
    folded_lower = fold(value)
    folded_upper = folded_lower.upper()
    found = {ref for ref in REFERENCE.findall(folded_upper) if not ref.startswith("SAN-MAN")}
    for num in _FIGURE_REF.findall(folded_lower):
        found.add(f"FIG-{int(num):02d}")
    for num in _TABLE_REF.findall(folded_lower):
        found.add(f"TAB-{int(num)}")
    for num in _EVENT_REF.findall(folded_lower):
        found.add(f"EVT-{int(num)}")
    return found


def clean_whitespace(value: str) -> str:
    value = value.replace("·", "'").replace("’", "'")
    return re.sub(r"\s+", " ", value).strip()
