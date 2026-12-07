from datetime import datetime
from typing import Any, Mapping, Sequence

from flask import Flask, jsonify, render_template, request

import db
import news_sources
from claim_analysis import entity_engine, event_match_score, expand_query, extract_entities
from pipeline import (
    Checker,
    assess_evidence,
    context_findings_from_reviews,
    evidence_stance,
    extract_claims,
)

app = Flask(__name__)
db.init_db()
checker = Checker(db.load_facts())

MAX_CHARS = 4000
MAX_NEWS_QUERY_CHARS = 300
MAX_NEWS_CLAIMS = 3
WEB_EVIDENCE_RELIABILITY = 0.6


def web_evidence_for_claim(
    claim: str,
    exclude_url: str | None = None,
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    search_query = expand_query(claim)
    results = news_sources.search_web_evidence(search_query)
    ranked = _rank_candidates(
        claim, [f"{result['title']}. {result['content']}" for result in results],
    )
    for index, relevance, event_match in ranked:
        result = results[index]
        if result["url"] in seen_urls or result["url"] == exclude_url:
            continue
        seen_urls.add(result["url"])
        nli = checker.verifier.judge(claim, result["content"])
        evidence.append({
            "fact_id": None,
            "title": result["title"],
            "statement": f"{result['title']}: {result['content']}",
            "content": result["content"],
            "source": result["source"],
            "homepage": result["url"],
            "url": result["url"],
            "reliability": WEB_EVIDENCE_RELIABILITY,
            "similarity": round(result["score"], 3),
            "retrieval_score": round(relevance, 3),
            "event_match": round(event_match, 3),
            **{name: round(value, 3) for name, value in nli.items()},
        })
    return evidence


def _apply_evidence_assessment(
    claim: dict[str, Any],
    context_findings: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    for evidence in claim["evidence"]:
        evidence["stance"] = evidence_stance(evidence)
    assessment = assess_evidence(claim["evidence"], context_findings)
    claim.update({
        "verdict": assessment["legacy_verdict"],
        "confidence": assessment["model_confidence"],
        "verification_label": assessment["verification_label"],
        "model_confidence": assessment["model_confidence"],
        "evidence_sufficiency": assessment["evidence_sufficiency"],
        "context_findings": context_findings or [],
    })


def _rank_candidates(
    query: str,
    documents: Sequence[str],
) -> list[tuple[int, float, float]]:
    ranked = checker.retriever.rank_documents(
        expand_query(query), documents,
    )
    combined: list[tuple[int, float, float]] = []
    for index, relevance in ranked:
        event_match = event_match_score(query, documents[index])
        score = 0.8 * relevance + 0.2 * event_match
        combined.append((index, min(1.0, score), event_match))
    combined.sort(key=lambda result: (-result[1], result[0]))
    return combined


def _date_parameter(
    body: Mapping[str, Any],
    name: str,
) -> tuple[str | None, str | None]:
    value = body.get(name)
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"{name} must be an ISO-8601 date or datetime string."
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None, f"{name} must be an ISO-8601 date or datetime string."
    return value, None


def _date_range(
    body: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None]:
    from_date, error = _date_parameter(body, "from")
    if error:
        return None, None, error
    to_date, error = _date_parameter(body, "to")
    if error:
        return None, None, error
    if from_date and to_date:
        start = datetime.fromisoformat(from_date.replace("Z", "+00:00")).date()
        end = datetime.fromisoformat(to_date.replace("Z", "+00:00")).date()
        if start > end:
            return None, None, "'from' date must be on or before 'to' date."
    return from_date, to_date, None


def _fact_checks_for_claim(
    claim: str,
    warnings: list[str],
) -> list[dict[str, Any]]:
    if not news_sources.fact_check_configured():
        return []
    try:
        return news_sources.search_fact_checks(expand_query(claim))
    except news_sources.ProviderNotConfigured:
        return []
    except news_sources.ProviderError as exc:
        warnings.append(str(exc))
        return []


@app.get("/")
def home():
    return render_template("index.html", engine=checker.engine,
                           fact_count=len(checker.retriever.facts),
                           web_search_enabled=news_sources.tavily_configured())


@app.post("/api/check")
def check():
    body: Mapping[str, Any] | None = request.get_json(silent=True)
    if not isinstance(body, Mapping):
        return jsonify(error="Request body must be a JSON object."), 400
    raw_text = body.get("text")
    if raw_text is not None and not isinstance(raw_text, str):
        return jsonify(error="Text must be a string."), 400
    text = (raw_text or "").strip()
    if not text:
        return jsonify(error="Paste some text first."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Keep it under {MAX_CHARS} characters."), 400
    claims = checker.run(text)
    warnings: list[str] = []
    web_search = news_sources.tavily_configured()
    if not web_search:
        warnings.append("Tavily web search is disabled: set TAVILY_API_KEY. Showing local knowledge-base matches only.")
    else:
        for claim in claims:
            try:
                web_evidence = web_evidence_for_claim(claim["claim"])
            except news_sources.ProviderError as exc:
                warnings.append(str(exc))
                continue
            claim["evidence"].extend(web_evidence)
    if not news_sources.fact_check_configured():
        warnings.append(
            "Google Fact Check search is disabled: set GOOGLE_FACT_CHECK_API_KEY."
        )
    for claim in claims:
        reviews = _fact_checks_for_claim(claim["claim"], warnings)
        context_findings = context_findings_from_reviews(claim["claim"], reviews)
        claim["fact_checks"] = reviews
        _apply_evidence_assessment(claim, context_findings)
    sub_id = db.save_result(text, checker.engine, claims)
    return jsonify(submission_id=sub_id, engine=checker.engine, claims=claims,
                   web_search=web_search, claim_analysis_engine=entity_engine(),
                   warnings=list(dict.fromkeys(warnings)))


@app.post("/api/news/check")
def check_news():
    body: Mapping[str, Any] | None = request.get_json(silent=True)
    if not isinstance(body, Mapping):
        return jsonify(error="Request body must be a JSON object."), 400
    raw_query = body.get("query")
    if raw_query is not None and not isinstance(raw_query, str):
        return jsonify(error="Query must be a string."), 400
    query = (raw_query or "").strip()
    if not query:
        return jsonify(error="Enter a topic or search phrase."), 400
    if len(query) > MAX_NEWS_QUERY_CHARS:
        return jsonify(error=f"Keep the search under {MAX_NEWS_QUERY_CHARS} characters."), 400

    from_date, to_date, date_error = _date_range(body)
    if date_error:
        return jsonify(error=date_error), 400
    articles, warnings = news_sources.fetch_articles(
        expand_query(query), from_date=from_date, to_date=to_date,
    )
    article_texts = [
        f"{article['title']}. {article['content']}" for article in articles
    ]
    ranked_articles = _rank_candidates(query, article_texts)
    articles: list[dict[str, Any]] = [
        {
            **articles[index],
            "entities": extract_entities(article_texts[index]),
            "retrieval_score": round(score, 3),
            "event_match": round(event_match, 3),
        }
        for index, score, event_match in ranked_articles
    ]
    tavily_ready = news_sources.tavily_configured()
    if not tavily_ready:
        warnings.append("Claim verification is disabled: set TAVILY_API_KEY to enable Tavily web search.")
    if not news_sources.fact_check_configured():
        warnings.append(
            "Google Fact Check search is disabled: set GOOGLE_FACT_CHECK_API_KEY."
        )

    article_text: dict[str, str] = {
        article["url"]: article["content"] for article in articles
    }
    if tavily_ready and articles:
        try:
            extracted, extraction_warnings = news_sources.extract_article_text(
                [article["url"] for article in articles]
            )
            article_text.update(extracted)
            warnings.extend(extraction_warnings)
        except news_sources.ProviderError as exc:
            warnings.append(str(exc))

    for article in articles:
        article_claims: list[dict[str, Any]] = []
        found_claims = extract_claims(article_text[article["url"]])[:MAX_NEWS_CLAIMS]
        for claim, check_score in found_claims:
            evidence: list[dict[str, Any]] = []
            verification_status = "not_configured" if not tavily_ready else "checked"
            if tavily_ready:
                try:
                    evidence = web_evidence_for_claim(claim, exclude_url=article["url"])
                except news_sources.ProviderError as exc:
                    warnings.append(str(exc))
                    verification_status = "error"

            reviews = _fact_checks_for_claim(claim, warnings)
            context_findings = context_findings_from_reviews(claim, reviews)
            result: dict[str, Any] = {
                "claim": claim,
                "check_score": check_score,
                "entities": extract_entities(claim),
                "verification_status": verification_status,
                "fact_checks": reviews,
                "evidence": evidence,
            }
            _apply_evidence_assessment(result, context_findings)
            if verification_status in {"not_configured", "error"}:
                result["verdict"] = "not_checked"
                result["confidence"] = None
                result["model_confidence"] = None
            article_claims.append(result)
        article["claims"] = article_claims

    return jsonify(query=query, articles=articles, warnings=list(dict.fromkeys(warnings)),
                   engine=checker.engine, claim_analysis_engine=entity_engine())


@app.get("/api/history")
def history():
    return jsonify(
        recent=db.recent_claims(),
        totals=db.stats(),
        verification_totals=db.verification_stats(),
    )


@app.get("/api/health")
def health():
    return jsonify(status="ok", engine=checker.engine,
                   claim_analysis_engine=entity_engine())


if __name__ == "__main__":
    app.run(debug=True)
