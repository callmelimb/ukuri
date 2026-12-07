"""
The claim-checking pipeline.

    text -> sentences -> check-worthy claims -> retrieve evidence -> NLI -> verdict

Two engines:
  neural : sentence-transformers for retrieval + a DeBERTa NLI model
  lite   : TF-IDF retrieval + rule-based NLI (no downloads, good for demos/tests)
The app tries neural first and drops to lite if the models can't load.
"""
import math
import os
import re
from collections import Counter
from typing import Any, Literal, Mapping, Sequence
from urllib.parse import urlsplit

from claim_analysis import expand_query, extract_entities, spacy_sentences

MAX_CLAIMS = 8
TOP_K = 3
MIN_SOURCE_RELIABILITY = 0.6
MIN_NLI_EVIDENCE_SCORE = 0.7
PRIMARY_SOURCE_RELIABILITY = 0.85
PRIMARY_SOURCE_NLI_SCORE = 0.8
MIN_INDEPENDENT_SOURCES = 2

STOP = set("a an the of in on at to is are was were be been being it its this that these those "
           "and or for with as by from has have had will would can could than then so".split())
NEGATIONS = {"not", "no", "never", "cannot", "cant", "dont", "doesnt", "isnt", "arent",
             "wasnt", "werent", "neither", "nor", "without", "didnt", "wont"}
ASSERT_WORDS = {"is", "are", "was", "were", "has", "have", "had", "causes", "cause", "cures",
                "cure", "kills", "prevents", "increased", "decreased", "found", "proved",
                "contains", "became", "caused", "spreads", "lasted", "walked", "landed"}
OPINION_WORDS = {"think", "believe", "feel", "should", "best", "worst", "love", "hate",
                 "beautiful", "ugly", "amazing", "awful", "maybe", "perhaps", "probably", "wish"}


# ---------- text helpers ----------

def tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())   # 8,849 -> 8849
    text = text.replace("'", "").replace("\u2019", "")
    out = []
    for t in re.findall(r"[a-z0-9]+", text):
        if t in STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.isdigit():
            t = t[:-1]
        out.append(t)
    return out


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text)))


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    sentences = spacy_sentences(text)
    if sentences is not None:
        return sentences
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    return [p.strip() for p in parts if p.strip()]


# ---------- step 1: claim detection ----------

def check_worthiness(sentence: str) -> float:
    """Rough 0-1 score for 'does this sentence state a checkable fact?'"""
    words = sentence.split()
    if len(words) < 3 or sentence.endswith("?"):
        return 0.0
    low = set(re.findall(r"[a-z']+", sentence.lower()))
    score = 0.0
    if re.search(r"\d", sentence):
        score += 0.3
    caps = [w for w in words[1:] if w[:1].isupper()]
    if caps:
        score += 0.25
    if low & ASSERT_WORDS:
        score += 0.25
    if low & NEGATIONS:
        score += 0.05
    if low & OPINION_WORDS:
        score -= 0.4
    if low & {"i", "my", "me", "we", "you", "lol"}:
        score -= 0.2
    # plain lowercase statements like "vaccines cause autism" still count a little
    score += 0.15
    return max(0.0, min(1.0, score))


def extract_claims(text: str, threshold: float = 0.35) -> list[tuple[str, float]]:
    found = []
    for s in split_sentences(text):
        sc = check_worthiness(s)
        if sc >= threshold:
            found.append((s, round(sc, 2)))
    found.sort(key=lambda x: -x[1])
    return found[:MAX_CLAIMS]


# ---------- step 2: retrieval ----------

class Retriever:
    BM25_K1 = 1.5
    BM25_B = 0.75
    RRF_K = 60

    def __init__(
        self,
        facts: Sequence[Mapping[str, Any]],
        lite: bool = False,
    ) -> None:
        self.facts = facts
        self.doc_tokens = [tokens(f["statement"]) for f in facts]
        self._build_keyword_indexes(self.doc_tokens)
        self.model = None
        if not lite and facts:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                self.vecs = self.model.encode([f["statement"] for f in facts],
                                              normalize_embeddings=True)
            except Exception:
                self.model = None
        self.min_sim = 0.30 if self.model is not None else 0.12

    @property
    def neural(self):
        return self.model is not None

    def _build_keyword_indexes(self, docs: Sequence[Sequence[str]]) -> None:
        self.idf, self.doc_vecs = self._build_tfidf_index(docs)
        self.doc_freq = Counter(t for d in docs for t in set(d))
        self.avg_doc_len = sum(map(len, docs)) / len(docs) if docs else 0.0
        self.doc_lengths = [len(d) for d in docs]

    @staticmethod
    def _build_tfidf_index(
        docs: Sequence[Sequence[str]],
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        tfidf = [Retriever._tfidf(d, idf) for d in docs]
        return idf, tfidf

    @staticmethod
    def _tfidf(
        toks: Sequence[str],
        idf: Mapping[str, float],
    ) -> dict[str, float]:
        tf = Counter(toks)
        vec = {t: c * idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def _positive_rankings(
        score_lists: Sequence[Sequence[float]],
    ) -> list[list[tuple[int, float]]]:
        rankings = []
        for scores in score_lists:
            ranked = sorted(
                ((i, score) for i, score in enumerate(scores) if score > 0),
                key=lambda item: (-item[1], item[0]),
            )
            if ranked:
                rankings.append(ranked)
        return rankings

    @classmethod
    def _fuse_rankings(
        cls,
        score_lists: Sequence[Sequence[float]],
        k: int,
    ) -> list[tuple[int, float]]:
        rankings = cls._positive_rankings(score_lists)
        if not rankings:
            return []
        totals = Counter()
        for ranked in rankings:
            for rank, (index, _) in enumerate(ranked, start=1):
                totals[index] += 1 / (cls.RRF_K + rank)
        normalizer = len(rankings) / (cls.RRF_K + 1)
        fused = [(i, score / normalizer) for i, score in totals.items()]
        fused.sort(key=lambda item: (-item[1], item[0]))
        return fused[:k]

    @staticmethod
    def _bm25_scores(
        query_tokens: Sequence[str],
        docs: Sequence[Sequence[str]],
        doc_freq: Mapping[str, int],
        doc_lengths: Sequence[int],
        avg_doc_len: float,
    ) -> list[float]:
        if not docs or not avg_doc_len:
            return [0.0] * len(docs)
        n_docs = len(docs)
        scores = []
        for doc, doc_len in zip(docs, doc_lengths):
            term_freq = Counter(doc)
            score = 0.0
            for term in set(query_tokens):
                frequency = term_freq.get(term, 0)
                if not frequency:
                    continue
                document_frequency = doc_freq.get(term, 0)
                inverse_frequency = math.log(
                    1 + (n_docs - document_frequency + 0.5) /
                    (document_frequency + 0.5)
                )
                denominator = frequency + Retriever.BM25_K1 * (
                    1 - Retriever.BM25_B + Retriever.BM25_B * doc_len / avg_doc_len
                )
                score += inverse_frequency * (
                    frequency * (Retriever.BM25_K1 + 1) / denominator
                )
            scores.append(score)
        return scores

    def _semantic_scores(
        self,
        query: str,
        documents: Sequence[str],
    ) -> list[float] | None:
        if self.model is None or not documents:
            return None
        vectors = self.model.encode([query, *documents], normalize_embeddings=True)
        query_vector = vectors[0]
        return (vectors[1:] @ query_vector).tolist()

    def rank_documents(
        self,
        query: str,
        documents: Sequence[str],
        k: int | None = None,
    ) -> list[tuple[int, float]]:
        """Rank an external candidate list using the same hybrid signals."""
        if not documents:
            return []
        query_tokens = tokens(query)
        document_tokens = [tokens(document) for document in documents]
        idf, document_vectors = self._build_tfidf_index(document_tokens)
        query_vector = self._tfidf(query_tokens, idf)
        tfidf_scores = [
            sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            for vector in document_vectors
        ]
        document_frequency = Counter(
            term for document in document_tokens for term in set(document)
        )
        average_length = sum(map(len, document_tokens)) / len(document_tokens) or 1.0
        bm25_scores = self._bm25_scores(
            query_tokens,
            document_tokens,
            document_frequency,
            [len(document) for document in document_tokens],
            average_length,
        )
        score_lists = [bm25_scores, tfidf_scores]
        semantic_scores = self._semantic_scores(query, documents)
        if semantic_scores is not None:
            score_lists.append([
                score if score >= self.min_sim else 0.0 for score in semantic_scores
            ])
        return self._fuse_rankings(score_lists, k or len(documents))

    def search(
        self,
        claim: str,
        k: int = TOP_K,
    ) -> list[tuple[Mapping[str, Any], float]]:
        if not self.facts:
            return []
        query_tokens = tokens(claim)
        query_vector = self._tfidf(query_tokens, self.idf)
        tfidf_scores = [
            sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            for vector in self.doc_vecs
        ]
        bm25_scores = self._bm25_scores(
            query_tokens, self.doc_tokens, self.doc_freq,
            self.doc_lengths, self.avg_doc_len,
        )
        score_lists = [bm25_scores, tfidf_scores]
        display_scores = tfidf_scores
        if self.model is not None:
            q = self.model.encode([claim], normalize_embeddings=True)[0]
            semantic_scores = (self.vecs @ q).tolist()
            display_scores = semantic_scores
            score_lists.append([
                score if score >= self.min_sim else 0.0 for score in semantic_scores
            ])
        ranked = self._fuse_rankings(score_lists, k)
        return [(self.facts[i], float(display_scores[i])) for i, _ in ranked]


# ---------- step 3: NLI ----------

class Verifier:
    MODEL = "cross-encoder/nli-deberta-v3-small"

    def __init__(self, lite: bool = False) -> None:
        self.model = None
        if not lite:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.torch = torch
                self.tok = AutoTokenizer.from_pretrained(self.MODEL)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL).eval()
                self.labels = [self.model.config.id2label[i].lower()
                               for i in range(self.model.config.num_labels)]
            except Exception:
                self.model = None

    @property
    def neural(self):
        return self.model is not None

    def judge(self, claim: str, fact: str) -> dict[str, float]:
        """premise = trusted fact, hypothesis = the claim."""
        return self._neural(claim, fact) if self.model is not None else self._lite(claim, fact)

    def _neural(self, claim: str, fact: str) -> dict[str, float]:
        enc = self.tok(fact, claim, return_tensors="pt", truncation=True)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**enc).logits[0], dim=-1).tolist()
        by = dict(zip(self.labels, probs))
        return {"entail": by.get("entailment", 0.0),
                "contradict": by.get("contradiction", 0.0),
                "neutral": by.get("neutral", 0.0)}

    def _lite(self, claim: str, fact: str) -> dict[str, float]:
        c_tok, f_tok = set(tokens(claim)), set(tokens(fact))
        c_content = {t for t in c_tok if t not in NEGATIONS}
        f_content = {t for t in f_tok if t not in NEGATIONS}
        if not c_content:
            return {"entail": 0.0, "contradict": 0.0, "neutral": 1.0}
        overlap = len(c_content & f_content) / len(c_content)
        neg_flip = bool(c_tok & NEGATIONS) != bool(f_tok & NEGATIONS)
        c_nums, f_nums = numbers(claim), numbers(fact)
        num_clash = bool(c_nums and f_nums and not (c_nums & f_nums))

        if overlap >= 0.6 and (neg_flip or num_clash):
            return {"entail": 0.05, "contradict": min(0.95, 0.5 + overlap / 2), "neutral": 0.1}
        if overlap >= 0.8:
            return {"entail": min(0.95, overlap), "contradict": 0.03, "neutral": 0.1}
        return {"entail": 0.1, "contradict": 0.05, "neutral": 0.85}


# ---------- step 4: evidence assessment and verdict ----------

def _source_key(evidence: Mapping[str, Any]) -> str | None:
    for field in ("url", "homepage"):
        value = str(evidence.get(field) or "")
        host = urlsplit(value).hostname
        if host:
            return host.casefold().removeprefix("www.")
    source = str(evidence.get("source") or "").strip().casefold()
    return f"source:{source}" if source else None


def evidence_stance(
    evidence: Mapping[str, Any],
) -> Literal["neutral", "supporting", "contradicting"]:
    """Return the NLI stance for display; this alone does not establish sufficiency."""
    entail = float(evidence.get("entail", 0.0))
    contradict = float(evidence.get("contradict", 0.0))
    if max(entail, contradict) < MIN_NLI_EVIDENCE_SCORE or entail == contradict:
        return "neutral"
    return "supporting" if entail > contradict else "contradicting"


def _qualifying_sources(
    evidence: Sequence[Mapping[str, Any]],
    stance: Literal["supporting", "contradicting"],
) -> dict[str, tuple[float, float]]:
    score_key = "entail" if stance == "supporting" else "contradict"
    sources = {}
    for item in evidence:
        reliability = float(item.get("reliability", 0.0))
        score = float(item.get(score_key, 0.0))
        source = _source_key(item)
        if (
            source is None
            or reliability < MIN_SOURCE_RELIABILITY
            or score < MIN_NLI_EVIDENCE_SCORE
        ):
            continue
        previous = sources.get(source)
        if previous is None or score > previous[0]:
            sources[source] = (score, reliability)
    return sources


def _enough_sources(sources: Mapping[str, tuple[float, float]]) -> bool:
    return (
        any(
            reliability >= PRIMARY_SOURCE_RELIABILITY
            and score >= PRIMARY_SOURCE_NLI_SCORE
            for score, reliability in sources.values()
        )
        or len(sources) >= MIN_INDEPENDENT_SOURCES
    )


def _normalized_claim(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def _review_source(review: Mapping[str, Any], review_url: str) -> str | None:
    publisher_site = str(review.get("publisher_site") or "").strip()
    site_url = (
        publisher_site
        if "://" in publisher_site
        else f"//{publisher_site}" if publisher_site else review_url
    )
    return urlsplit(site_url).hostname


def context_findings_from_reviews(
    claim: str,
    reviews: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Accept only exact-claim, explicitly context-rated, cited independent reviews."""
    findings = []
    seen_sources = set()
    claim_key = _normalized_claim(claim)
    context_terms = ("misleading", "out of context", "missing context", "lacks context")
    for review in reviews:
        rating = str(review.get("rating") or "").casefold()
        if rating.strip().startswith("not misleading"):
            continue
        if not any(term in rating for term in context_terms):
            continue
        if _normalized_claim(review.get("claim")) != claim_key:
            continue
        publisher = str(review.get("publisher") or "").strip()
        url = str(review.get("url") or "").strip()
        parsed_url = urlsplit(url)
        if not publisher or parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            continue
        source = _review_source(review, url)
        if not source:
            continue
        source = source.casefold().removeprefix("www.")
        if source in seen_sources:
            continue
        seen_sources.add(source)
        findings.append({
            "claim": review.get("claim", ""),
            "title": review.get("title", ""),
            "publisher": publisher,
            "rating": review.get("rating", ""),
            "url": url,
            "source": source,
        })
    return findings


def assess_evidence(
    evidence: Sequence[Mapping[str, Any]],
    context_findings: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Require corroboration or one highly reliable source; keep confidence separate."""
    supporting = _qualifying_sources(evidence, "supporting")
    contradicting = _qualifying_sources(evidence, "contradicting")
    support_is_sufficient = _enough_sources(supporting)
    refutation_is_sufficient = _enough_sources(contradicting)
    context_source_count = len({
        finding.get("source") for finding in (context_findings or [])
        if finding.get("source")
    })

    if supporting and contradicting:
        label = "UNVERIFIED"
        status = "conflicting"
        reason = "Credible evidence supports and contradicts the claim."
    elif context_source_count >= MIN_INDEPENDENT_SOURCES:
        label = "MISLEADING"
        status = "sufficient"
        reason = "Independent published reviews explicitly identify missing or distorted context."
    elif support_is_sufficient:
        label = "VERIFIED"
        status = "sufficient"
        reason = "Supporting evidence meets the source-quality and corroboration threshold."
    elif refutation_is_sufficient:
        label = "FALSE"
        status = "sufficient"
        reason = "Contradicting evidence meets the source-quality and corroboration threshold."
    else:
        label = "UNVERIFIED"
        status = "insufficient"
        reason = "Available evidence does not meet the source-quality and corroboration threshold."

    best_confidence = max(
        (
            max(float(item.get("entail", 0.0)), float(item.get("contradict", 0.0)))
            * float(item.get("reliability", 0.0))
            for item in evidence
        ),
        default=0.0,
    )
    legacy_verdict = {
        "VERIFIED": "supported",
        "FALSE": "refuted",
        "MISLEADING": "unclear",
        "UNVERIFIED": "unclear",
    }[label]
    return {
        "verification_label": label,
        "legacy_verdict": legacy_verdict,
        "model_confidence": round(best_confidence, 2),
        "evidence_sufficiency": {
            "status": status,
            "supporting_source_count": len(supporting),
            "contradicting_source_count": len(contradicting),
            "context_finding_source_count": context_source_count,
            "reason": reason,
        },
    }


def decide(
    evidence: Sequence[Mapping[str, Any]],
) -> tuple[str, float]:
    """Compatibility wrapper returning the legacy verdict and NLI score."""
    assessment = assess_evidence(evidence)
    return assessment["legacy_verdict"], assessment["model_confidence"]


class Checker:
    def __init__(
        self,
        facts: Sequence[Mapping[str, Any]],
        lite: bool | None = None,
    ) -> None:
        if lite is None:
            lite = os.environ.get("UKURI_LITE") == "1"
        self.retriever = Retriever(facts, lite=lite)
        self.verifier = Verifier(lite=lite)
        self.engine = "neural" if (self.retriever.neural and self.verifier.neural) else "lite"

    def run(self, text: str) -> list[dict[str, Any]]:
        results = []
        for claim, score in extract_claims(text):
            entities = extract_entities(claim)
            evidence = []
            for fact, sim in self.retriever.search(expand_query(claim)):
                nli = self.verifier.judge(claim, fact["statement"])
                evidence.append({
                    "fact_id": fact["id"], "statement": fact["statement"],
                    "source": fact["source"], "homepage": fact["homepage"],
                    "reliability": fact["reliability"],
                    "similarity": round(sim, 3),
                    **{k: round(v, 3) for k, v in nli.items()},
                })
            for item in evidence:
                item["stance"] = evidence_stance(item)
            assessment = assess_evidence(evidence)
            results.append({
                "claim": claim,
                "check_score": score,
                "verdict": assessment["legacy_verdict"],
                "confidence": assessment["model_confidence"],
                "verification_label": assessment["verification_label"],
                "model_confidence": assessment["model_confidence"],
                "evidence_sufficiency": assessment["evidence_sufficiency"],
                "context_findings": [],
                "entities": entities,
                "evidence": evidence,
            })
        return results
