"""Claim-adjacent NLP helpers for sentence boundaries and entity-aware search."""
import re
import unicodedata
from datetime import datetime
from typing import Any, Sequence

SPACY_MODEL = "en_core_web_sm"

_ALIASES = {
    "United States": (
        ("United States of America", "GPE"),
        ("United States", "GPE"),
        ("U.S.", "GPE"),
        ("USA", "GPE"),
        ("US", "GPE"),
    ),
    "United Kingdom": (
        ("United Kingdom", "GPE"),
        ("Great Britain", "GPE"),
        ("Britain", "GPE"),
        ("U.K.", "GPE"),
        ("UK", "GPE"),
    ),
    "Democratic Republic of the Congo": (
        ("Democratic Republic of the Congo", "GPE"),
        ("Congo-Kinshasa", "GPE"),
        ("DR Congo", "GPE"),
        ("DRC", "GPE"),
    ),
    "Rwanda": (
        ("Republic of Rwanda", "GPE"),
        ("Rwanda", "GPE"),
    ),
    "United Nations": (
        ("United Nations", "ORG"),
        ("UN", "ORG"),
    ),
    "World Health Organization": (
        ("World Health Organization", "ORG"),
        ("WHO", "ORG"),
    ),
    "European Union": (
        ("European Union", "ORG"),
        ("EU", "ORG"),
    ),
}

_SHORT_ALIASES = {"US", "U.S.", "USA", "UK", "U.K.", "DRC", "UN", "WHO", "EU"}
_ALIAS_PATTERNS = [
    (
        re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])",
            0 if alias in _SHORT_ALIASES else re.IGNORECASE,
        ),
        canonical,
        label,
    )
    for canonical, aliases in _ALIASES.items()
    for alias, label in aliases
]
_PROPER_NAME = re.compile(
    r"\b(?:[A-Z][a-z]+|[A-Z]{2,})"
    r"(?:\s+(?:(?:of|the|and|for|in|on)\s+)?(?:[A-Z][a-z]+|[A-Z]{2,}))*\b"
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_DATE = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|"
    r"(?:19|20)\d{2}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2}(?:,\s*\d{4})?|"
    r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?:\s+\d{4})?)\b",
    re.IGNORECASE,
)
_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%B %d %Y", "%d %B %Y")
_IGNORED_NAMES = {
    "a", "an", "the", "this", "that", "today", "yesterday", "vaccines",
    "measles", "earth", "people", "breaking", "report", "according", "new",
}
_STOP_TERMS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "into", "is", "it", "of", "on", "or", "that", "the", "to",
    "was", "were", "with",
}

_nlp_attempted = False
_nlp = None


def _get_nlp() -> Any | None:
    global _nlp_attempted, _nlp
    if _nlp_attempted:
        return _nlp
    _nlp_attempted = True
    try:
        import spacy
    except ImportError:
        return None
    try:
        _nlp = spacy.load(SPACY_MODEL)
    except OSError:
        return None
    return _nlp


def entity_engine() -> str:
    return "spacy" if _get_nlp() is not None else "heuristic"


def spacy_sentences(text: str) -> list[str] | None:
    nlp = _get_nlp()
    if nlp is None:
        return None
    return [sentence.text.strip() for sentence in nlp(text).sents if sentence.text.strip()]


def _normalize_date(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value.strip())
    if re.fullmatch(r"[A-Za-z]+\s+\d{4}", cleaned):
        for date_format in ("%B %Y", "%b %Y"):
            try:
                return datetime.strptime(cleaned, date_format).strftime("%Y-%m")
            except ValueError:
                continue
    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, date_format).date().isoformat()
        except ValueError:
            continue
    year = _YEAR.search(cleaned)
    return year.group(0) if year else cleaned.casefold()


def normalize_entity(value: str) -> str:
    cleaned = unicodedata.normalize("NFKC", value).strip()
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    key = re.sub(r"[^\w\s]", "", cleaned.casefold())
    key = re.sub(r"\s+", " ", key).strip()
    for canonical, aliases in _ALIASES.items():
        if any(key == re.sub(r"[^\w\s]", "", alias.casefold()).strip()
               for alias, _ in aliases):
            return canonical.casefold()
    return re.sub(r"\s+", " ", cleaned).casefold()


def _mentions(
    text: str,
    model_entities: Sequence[tuple[str, str]] = (),
) -> list[dict[str, str]]:
    candidates = list(model_entities)
    for pattern, canonical, label in _ALIAS_PATTERNS:
        candidates.extend((match.group(0), label) for match in pattern.finditer(text))
    candidates.extend((match.group(0), "DATE") for match in _DATE.finditer(text))
    if not model_entities:
        candidates.extend((match.group(0), "ENTITY") for match in _PROPER_NAME.finditer(text))

    entities = []
    seen = {}
    for surface, label in candidates:
        surface = re.sub(r"\s+", " ", surface).strip(" \t\r\n.,;:!?\"'()[]{}")
        if not surface or surface.casefold() in _IGNORED_NAMES:
            continue
        normalized = _normalize_date(surface) if label == "DATE" else normalize_entity(surface)
        if normalized in seen:
            index = seen[normalized]
            if entities[index]["label"] == "ENTITY" and label != "ENTITY":
                entities[index] = {
                    "text": surface, "normalized": normalized, "label": label,
                }
            continue
        seen[normalized] = len(entities)
        entities.append({"text": surface, "normalized": normalized, "label": label})
    return entities


def extract_entities(text: str) -> list[dict[str, str]]:
    nlp = _get_nlp()
    if nlp is None:
        return _mentions(text)
    doc = nlp(text)
    model_entities = [(entity.text, entity.label_) for entity in doc.ents]
    return _mentions(text, model_entities)


def expand_query(query: str, max_aliases: int = 3) -> str:
    """Append a few known canonical names/aliases without changing the claim."""
    lowered = query.casefold()
    expansions = []
    for entity in extract_entities(query):
        canonical = entity["normalized"]
        aliases = next(
            (values for name, values in _ALIASES.items() if name.casefold() == canonical),
            (),
        )
        for alias, _ in aliases:
            if alias.casefold() not in lowered and alias.casefold() not in expansions:
                expansions.append(alias.casefold())
                break
        if len(expansions) >= max_aliases:
            break
    return " ".join([query, *expansions]) if expansions else query


def event_match_score(query: str, candidate: str) -> float:
    """Estimate same-event relevance from normalized entities, dates, and terms."""
    query_entities = extract_entities(query)
    candidate_entities = extract_entities(candidate)
    query_names = {
        entity["normalized"] for entity in query_entities if entity["label"] != "DATE"
    }
    candidate_names = {
        entity["normalized"] for entity in candidate_entities if entity["label"] != "DATE"
    }
    entity_coverage = (
        len(query_names & candidate_names) / len(query_names) if query_names else 0.0
    )
    query_dates = {
        entity["normalized"] for entity in query_entities if entity["label"] == "DATE"
    }
    candidate_dates = {
        entity["normalized"] for entity in candidate_entities if entity["label"] == "DATE"
    }
    date_match = float(any(
        left == right or left.startswith(right + "-") or right.startswith(left + "-")
        for left in query_dates for right in candidate_dates
    ))
    query_terms = {
        term for term in re.findall(r"[a-z0-9]+", query.casefold())
        if term not in _STOP_TERMS and len(term) > 2
    }
    candidate_terms = {
        term for term in re.findall(r"[a-z0-9]+", candidate.casefold())
        if term not in _STOP_TERMS and len(term) > 2
    }
    term_coverage = (
        len(query_terms & candidate_terms) / len(query_terms) if query_terms else 0.0
    )
    return min(1.0, 0.65 * entity_coverage + 0.2 * date_match + 0.15 * term_coverage)
