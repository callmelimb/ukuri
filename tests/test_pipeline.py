import os
os.environ["UKURI_LITE"] = "1"
os.environ["UKURI_DB"] = ":memory:"   # replaced below by a temp file
os.environ["UKURI_DATABASE_BACKEND"] = "sqlite"
import sqlite3
import tempfile, sys
from urllib.parse import parse_qs, urlsplit
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ["UKURI_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")

import db
import app as web_app
import news_sources
import claim_analysis
from pipeline import (
    Checker,
    Retriever,
    assess_evidence,
    context_findings_from_reviews,
    extract_claims,
)
from unittest.mock import patch

db.init_db()
checker = Checker(db.load_facts(), lite=True)


def verdict_of(text):
    out = checker.run(text)
    assert out, f"no claim found in: {text}"
    return out[0]["verdict"]


def test_true_claim_supported():
    result = checker.run("Kigali is the capital of Rwanda.")[0]
    assert result["verdict"] == "supported"
    assert result["verification_label"] == "VERIFIED"
    assert result["evidence_sufficiency"]["status"] == "sufficient"


def test_negated_claim_refuted():
    result = checker.run("Vaccines cause autism.")[0]
    assert result["verdict"] == "refuted"
    assert result["verification_label"] == "FALSE"


def test_wrong_number_refuted():
    assert verdict_of("Mount Everest is 9,500 metres tall.") == "refuted"


def test_unknown_topic_unclear():
    assert verdict_of("The bakery on Main Street opened in 2019.") == "unclear"


def test_evidence_sufficiency_needs_independent_sources_or_one_primary_source():
    one_web_source = [{
        "source": "publisher",
        "url": "https://news.example.test/story",
        "reliability": 0.6,
        "entail": 0.95,
        "contradict": 0.01,
    }]
    assessment = assess_evidence(one_web_source)

    assert assessment["verification_label"] == "UNVERIFIED"
    assert assessment["evidence_sufficiency"]["status"] == "insufficient"
    assert assessment["evidence_sufficiency"]["supporting_source_count"] == 1

    primary_source = [{
        **one_web_source[0],
        "url": "https://official.example.test/report",
        "reliability": 0.95,
        "entail": 0.9,
    }]
    assessment = assess_evidence(primary_source)

    assert assessment["verification_label"] == "VERIFIED"
    assert assessment["evidence_sufficiency"]["status"] == "sufficient"


def test_same_publisher_is_not_independent_corroboration_and_conflicts_are_separate():
    evidence = [
        {
            "url": f"https://publisher.example.test/story-{index}",
            "reliability": 0.7,
            "entail": 0.8,
            "contradict": 0.02,
        }
        for index in range(2)
    ]
    assert assess_evidence(evidence)["verification_label"] == "UNVERIFIED"

    conflicting = evidence + [{
        "url": "https://another-publisher.example.test/story",
        "reliability": 0.7,
        "entail": 0.8,
        "contradict": 0.02,
    }] + [
        {
            "url": f"https://other-{index}.example.test/story",
            "reliability": 0.7,
            "entail": 0.02,
            "contradict": 0.8,
        }
        for index in range(2)
    ]
    assessment = assess_evidence(conflicting)

    assert assessment["verification_label"] == "UNVERIFIED"
    assert assessment["evidence_sufficiency"]["status"] == "conflicting"
    assert assessment["evidence_sufficiency"]["supporting_source_count"] == 2
    assert assessment["evidence_sufficiency"]["contradicting_source_count"] == 2


def test_misleading_requires_independent_explicit_source_backed_context_reviews():
    claim = "The city opened the bridge in 2024."
    reviews = [
        {
            "claim": claim,
            "publisher": "Review One",
            "rating": "Misleading, missing context",
            "url": "https://review-one.example.test/claim",
            "title": "The missing context",
        },
        {
            "claim": claim,
            "publisher": "Review One",
            "rating": "Out of context",
            "url": "https://review-one.example.test/another-review",
            "title": "Duplicate publisher",
        },
        {
            "claim": claim,
            "publisher": "Review Two",
            "rating": "Out of context",
            "url": "https://review-two.example.test/claim",
            "title": "Independent review",
        },
        {
            "claim": "A different claim",
            "publisher": "Review Three",
            "rating": "Misleading",
            "url": "https://review-three.example.test/claim",
            "title": "Wrong claim",
        },
    ]

    findings = context_findings_from_reviews(claim, reviews)
    assessment = assess_evidence([], findings)

    assert len(findings) == 2
    assert assessment["verification_label"] == "MISLEADING"
    assert assessment["evidence_sufficiency"]["context_finding_source_count"] == 2
    same_publisher = context_findings_from_reviews(claim, reviews[:2])
    assert len(same_publisher) == 1
    assert assess_evidence([], same_publisher)["verification_label"] == "UNVERIFIED"


def test_legacy_database_migration_preserves_claims_and_adds_assessment_columns(tmp_path, monkeypatch):
    database_path = tmp_path / "legacy.db"
    with sqlite3.connect(database_path) as connection:
        connection.executescript("""
            CREATE TABLE submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text TEXT NOT NULL,
                engine TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                submission_id INTEGER NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
                claim_text TEXT NOT NULL,
                check_score REAL NOT NULL,
                verdict TEXT NOT NULL CHECK (verdict IN ('supported','refuted','unclear')),
                confidence REAL NOT NULL
            );
            INSERT INTO submissions(raw_text, engine) VALUES ('old input', 'lite');
            INSERT INTO claims(submission_id, claim_text, check_score, verdict, confidence)
            VALUES (1, 'old claim', 0.7, 'supported', 0.9);
        """)
    monkeypatch.setattr(db, "DB_PATH", str(database_path))

    db.init_db()

    with db.connect() as connection:
        row = connection.execute(
            """SELECT claim_text, verdict, verification_label, evidence_sufficiency
               FROM claims WHERE id = 1"""
        ).fetchone()
        count = connection.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    assert dict(row) == {
        "claim_text": "old claim",
        "verdict": "supported",
        "verification_label": "VERIFIED",
        "evidence_sufficiency": "unknown",
    }
    assert count == 1


def test_opinions_and_questions_skipped():
    assert extract_claims("I think pineapple pizza is the worst. Is it going to rain?") == []


def test_entity_extraction_normalizes_aliases_and_dates():
    entities = claim_analysis.extract_entities(
        "U.S. officials met in Rwanda on 2024-03-10."
    )
    normalized = {(entity["normalized"], entity["label"]) for entity in entities}

    assert ("united states", "GPE") in normalized
    assert ("rwanda", "GPE") in normalized
    assert ("2024-03-10", "DATE") in normalized


def test_spacy_entities_and_sentence_boundaries_are_consumed_when_available():
    class FakeEntity:
        def __init__(self, text, label):
            self.text = text
            self.label_ = label

    class FakeSentence:
        def __init__(self, text):
            self.text = text

    class FakeDoc:
        ents = [FakeEntity("Acme Labs", "ORG"), FakeEntity("5 May 2024", "DATE")]
        sents = [FakeSentence("Acme Labs opened a facility."), FakeSentence("It cost $5m.")]

    class FakeNlp:
        def __call__(self, text):
            return FakeDoc()

    with patch.object(claim_analysis, "_get_nlp", return_value=FakeNlp()):
        entities = claim_analysis.extract_entities("Acme Labs opened a facility on 5 May 2024.")
        sentences = claim_analysis.spacy_sentences("ignored")

    assert ("acme labs", "ORG") in {
        (entity["normalized"], entity["label"]) for entity in entities
    }
    assert ("2024-05-05", "DATE") in {
        (entity["normalized"], entity["label"]) for entity in entities
    }
    assert sentences == ["Acme Labs opened a facility.", "It cost $5m."]


def test_alias_expansion_and_event_matching_help_link_coverage():
    query = "US officials met in Kigali in 2024."
    same_event = "Officials from the United States met in Kigali during 2024."
    other_event = "Officials from the United States met in Kigali during 2023."

    assert "united states of america" in claim_analysis.expand_query(query).casefold()
    assert claim_analysis.event_match_score(query, same_event) > (
        claim_analysis.event_match_score(query, other_event)
    )


def test_checker_includes_entities_without_changing_existing_claim_contract():
    claims = checker.run("Kigali is the capital of Rwanda.")

    assert claims[0]["claim"] == "Kigali is the capital of Rwanda."
    assert any(entity["normalized"].casefold() == "rwanda" for entity in claims[0]["entities"])


def test_check_rejects_non_object_json():
    response = web_app.app.test_client().post("/api/check", json=["text"])
    assert response.status_code == 400
    assert response.json == {"error": "Request body must be a JSON object."}


def test_check_rejects_non_string_text():
    response = web_app.app.test_client().post("/api/check", json={"text": 123})
    assert response.status_code == 400
    assert response.json == {"error": "Text must be a string."}


def test_check_adds_web_evidence_and_saves_it(monkeypatch):
    claim = "Orchid City exported 43 tonnes of tea in 2024."
    web_result = {
        "title": "Orchid City trade report",
        "url": "https://example.test/orchid-tea",
        "source": "example.test",
        "content": claim,
        "score": 0.91,
    }
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    with patch.object(news_sources, "search_web_evidence", return_value=[web_result]) as search:
        response = web_app.app.test_client().post("/api/check", json={"text": claim})
    assert response.status_code == 200
    assert search.call_count == 1
    result = response.json["claims"][0]
    assert result["verdict"] == "unclear"
    assert result["verification_label"] == "UNVERIFIED"
    assert result["evidence"][-1]["homepage"] == web_result["url"]
    with db.connect() as con:
        row = con.execute(
            "SELECT url FROM web_claim_evidence ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row["url"] == web_result["url"]


def test_check_warns_and_uses_local_facts_without_tavily(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with patch.object(news_sources, "search_web_evidence") as search:
        response = web_app.app.test_client().post(
            "/api/check", json={"text": "Kigali is the capital of Rwanda."})
    assert response.status_code == 200
    assert response.json["web_search"] is False
    assert any("TAVILY_API_KEY" in warning for warning in response.json["warnings"])
    assert response.json["claims"][0]["verdict"] == "supported"
    assert response.json["claim_analysis_engine"] in {"spacy", "heuristic"}
    assert any(
        entity["normalized"] == "rwanda"
        for entity in response.json["claims"][0]["entities"]
    )
    search.assert_not_called()


def test_check_enforces_4000_character_limit():
    client = web_app.app.test_client()
    accepted = client.post("/api/check", json={"text": "x" * 4000})
    rejected = client.post("/api/check", json={"text": "x" * 4001})
    assert accepted.status_code == 200
    assert rejected.status_code == 400


def test_rss_parser_extracts_article_metadata(monkeypatch):
    xml = b"""<rss><channel><title>Test Feed</title><item>
      <title>Rwanda has 30 districts</title><link>https://example.test/story</link>
      <description>Official figures confirm 30 districts.</description>
      <pubDate>Tue, 02 Dec 2026 10:00:00 GMT</pubDate>
    </item></channel></rss>"""
    monkeypatch.setattr(news_sources, "_read", lambda request, provider: xml)
    articles = news_sources._rss_entries("https://example.test/feed.xml")
    assert articles == [{
        "provider": "RSS",
        "title": "Rwanda has 30 districts",
        "url": "https://example.test/story",
        "source": "Test Feed",
        "published_at": "Tue, 02 Dec 2026 10:00:00 GMT",
        "content": "Official figures confirm 30 districts.",
    }]


def test_article_search_combines_newsapi_and_rss():
    newsapi = [{
        "provider": "NewsAPI", "title": "NewsAPI story",
        "url": "https://news.example.test/1", "source": "NewsAPI",
        "published_at": "", "content": "",
    }]
    rss = [{
        "provider": "RSS", "title": "RSS story",
        "url": "https://rss.example.test/1", "source": "RSS",
        "published_at": "", "content": "",
    }]
    with patch.object(news_sources, "_newsapi_articles", return_value=(newsapi, None)):
        with patch.object(news_sources, "_rss_articles", return_value=(rss, [])):
            articles, warnings = news_sources.fetch_articles("test", limit=2)
    assert [article["provider"] for article in articles] == ["NewsAPI", "RSS"]
    assert warnings == []


def test_news_check_uses_tavily_evidence(monkeypatch):
    article = {
        "provider": "RSS",
        "title": "Rwanda has 30 districts",
        "url": "https://example.test/story",
        "source": "Example",
        "published_at": "",
        "content": "Rwanda has 30 districts.",
    }
    evidence = [{
        "title": "Government of Rwanda",
        "url": "https://gov.example.test/districts",
        "source": "gov.example.test",
        "content": "Rwanda has 30 districts.",
        "score": 0.9,
    }]
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    with patch.object(news_sources, "fetch_articles", return_value=([article], [])):
        with patch.object(news_sources, "extract_article_text", return_value=({}, [])):
            with patch.object(news_sources, "search_web_evidence", return_value=evidence):
                response = web_app.app.test_client().post(
                    "/api/news/check", json={"query": "Rwanda districts"})
    assert response.status_code == 200
    result = response.json["articles"][0]["claims"][0]
    assert result["claim"] == "Rwanda has 30 districts."
    assert result["verification_status"] == "checked"
    assert result["verification_label"] == "UNVERIFIED"
    assert any(entity["normalized"] == "rwanda" for entity in result["entities"])
    assert result["evidence"][0]["url"] == evidence[0]["url"]


def test_homepage_includes_current_news_search():
    response = web_app.app.test_client().get("/")
    assert response.status_code == 200
    assert b"Search current news" in response.data


def test_homepage_displays_phase7_evidence_sufficiency_and_source_citations():
    response = web_app.app.test_client().get("/")

    assert response.status_code == 200
    assert b"Evidence sufficiency" in response.data
    assert b"Supporting sources" in response.data
    assert b"Contradicting sources" in response.data
    assert b"Model confidence" in response.data
    assert b"Published fact-check reviews" in response.data
    assert b"not calibrated" in response.data


def test_news_check_marks_claims_unchecked_without_tavily(monkeypatch):
    article = {
        "provider": "RSS",
        "title": "Rwanda has 30 districts",
        "url": "https://example.test/story",
        "source": "Example",
        "published_at": "",
        "content": "Rwanda has 30 districts.",
    }
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with patch.object(news_sources, "fetch_articles", return_value=([article], [])):
        response = web_app.app.test_client().post(
            "/api/news/check", json={"query": "Rwanda districts"})
    assert response.status_code == 200
    result = response.json["articles"][0]["claims"][0]
    assert result["verdict"] == "not_checked"
    assert result["verification_status"] == "not_configured"


def test_tavily_extraction_returns_text_by_source_url(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    response = {
        "results": [{
            "url": "https://example.test/story",
            "raw_content": "Article body with factual reporting.",
        }],
        "failed_results": [],
    }
    with patch.object(news_sources, "_json_request", return_value=response):
        extracted, warnings = news_sources.extract_article_text(
            ["https://example.test/story"])
    assert extracted == {"https://example.test/story": "Article body with factual reporting."}
    assert warnings == []


def test_hybrid_retriever_ranks_keyword_matches_and_returns_no_zero_match():
    facts = [
        {"id": 1, "statement": "Kigali is the capital of Rwanda."},
        {"id": 2, "statement": "Rwanda has thirty districts."},
        {"id": 3, "statement": "Apollo 11 landed on the Moon in 1969."},
    ]
    retriever = Retriever(facts, lite=True)

    matches = retriever.search("What is Rwanda's capital?", k=2)
    assert matches[0][0]["id"] == 1
    assert 0 <= matches[0][1] <= 1
    assert retriever.search("zzzzunmatched", k=3) == []


def test_external_hybrid_reranking_sorts_by_fused_relevance():
    retriever = Retriever([], lite=True)
    documents = [
        "Apollo 11 landed on the Moon in 1969.",
        "Kigali is the capital of Rwanda.",
        "Rwanda has thirty districts.",
    ]

    ranked = retriever.rank_documents("Rwanda capital city", documents)

    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]


def test_newsapi_search_uses_relevance_and_optional_dates(monkeypatch):
    monkeypatch.setenv("NEWSAPI_API_KEY", "test-key")
    response = {"status": "ok", "articles": []}
    with patch.object(news_sources, "_json_request", return_value=response) as request:
        articles, warning = news_sources._newsapi_articles(
            "Rwanda election", 5, "2024-01-01", "2024-02-01")

    params = parse_qs(urlsplit(request.call_args.args[0].full_url).query)
    assert params["sortBy"] == ["relevancy"]
    assert params["from"] == ["2024-01-01"]
    assert params["to"] == ["2024-02-01"]
    assert articles == []
    assert warning is None


def test_article_search_deduplicates_tracking_url_variants():
    news_article = {
        "provider": "NewsAPI",
        "title": "Same story",
        "url": "https://example.test/story?utm_source=newsletter",
        "source": "Example",
        "published_at": "",
        "content": "",
    }
    rss_article = {
        **news_article,
        "provider": "RSS",
        "url": "https://example.test/story/?fbclid=tracking",
    }
    with patch.object(news_sources, "_newsapi_articles", return_value=([news_article], None)):
        with patch.object(news_sources, "_rss_articles", return_value=([rss_article], [])):
            articles, warnings = news_sources.fetch_articles("same story", limit=2)

    assert len(articles) == 1
    assert articles[0]["provider"] == "NewsAPI"
    assert warnings == []


def test_google_fact_check_search_normalizes_review_metadata(monkeypatch):
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "test-key")
    response = {
        "claims": [{
            "text": "Claim text",
            "claimant": "Example speaker",
            "claimDate": "2024-01-01",
            "claimReview": [{
                "publisher": {"name": "Example Review", "site": "example.test"},
                "url": "https://example.test/fact-check",
                "title": "Review title",
                "reviewDate": "2024-01-03",
                "textualRating": "False",
            }],
        }],
    }

    with patch.object(news_sources, "_json_request", return_value=response):
        reviews = news_sources.search_fact_checks("Claim text")

    assert reviews == [{
        "claim": "Claim text",
        "claimant": "Example speaker",
        "claim_date": "2024-01-01",
        "title": "Review title",
        "publisher": "Example Review",
        "publisher_site": "example.test",
        "review_date": "2024-01-03",
        "rating": "False",
        "url": "https://example.test/fact-check",
    }]


def test_news_check_rejects_invalid_date_before_provider_call():
    with patch.object(news_sources, "fetch_articles") as fetch:
        response = web_app.app.test_client().post(
            "/api/news/check", json={"query": "Rwanda", "from": "last week"})

    assert response.status_code == 400
    assert "from must be an ISO-8601" in response.json["error"]
    fetch.assert_not_called()


def test_check_returns_google_fact_check_reviews_without_using_them_as_evidence(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "test-key")
    review = {
        "claim": "Kigali is the capital of Rwanda.",
        "claimant": "",
        "claim_date": "",
        "title": "Example review",
        "publisher": "Example",
        "publisher_site": "example.test",
        "review_date": "2025-01-01",
        "rating": "True",
        "url": "https://example.test/review",
    }
    with patch.object(news_sources, "search_fact_checks", return_value=[review]):
        response = web_app.app.test_client().post(
            "/api/check", json={"text": "Kigali is the capital of Rwanda."})

    assert response.status_code == 200
    claim = response.json["claims"][0]
    assert claim["fact_checks"] == [review]
    assert all(
        review["url"] not in {evidence.get("url"), evidence.get("homepage")}
        for evidence in claim["evidence"]
    )


def test_source_backed_context_reviews_drive_and_persist_misleading_label(monkeypatch):
    claim_text = "Kigali is the capital of Rwanda."
    reviews = [
        {
            "claim": claim_text,
            "claimant": "",
            "claim_date": "",
            "title": f"Context review {index}",
            "publisher": f"Review Publisher {index}",
            "publisher_site": f"review-{index}.example.test",
            "review_date": "2026-01-01",
            "rating": "Out of context" if index == 1 else "Misleading",
            "url": f"https://review-{index}.example.test/claim",
        }
        for index in (1, 2)
    ]
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_FACT_CHECK_API_KEY", "test-key")
    with patch.object(news_sources, "search_fact_checks", return_value=reviews):
        response = web_app.app.test_client().post(
            "/api/check", json={"text": claim_text})

    assert response.status_code == 200
    result = response.json["claims"][0]
    assert result["verification_label"] == "MISLEADING"
    assert result["evidence_sufficiency"]["context_finding_source_count"] == 2
    assert len(result["context_findings"]) == 2
    recent = db.recent_claims(1)[0]
    assert recent["verification_label"] == "MISLEADING"
    assert len(recent["context_findings"]) == 2


