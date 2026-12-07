import json

import db


def _use_supabase(monkeypatch):
    monkeypatch.setenv("UKURI_DATABASE_BACKEND", "supabase")
    monkeypatch.delenv("UKURI_DB", raising=False)
    monkeypatch.setenv("SUPABASE_URL", "https://project.example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")


def test_load_facts_maps_source_metadata(monkeypatch):
    _use_supabase(monkeypatch)

    def fake_request(_method, path, body=None, headers=None):
        if path.startswith("kb_facts?"):
            return (
                b'[{"id":11,"source_id":7,"statement":"Kigali is the capital.",'
                b'"topic":"geography"}]',
                {},
            )
        if path.startswith("sources?"):
            return (
                b'[{"id":7,"name":"Test Source","homepage":"https://example.test",'
                b'"reliability":0.9}]',
                {},
            )
        raise AssertionError(f"Unexpected Supabase request: {path}")

    monkeypatch.setattr(db, "_supabase_request", fake_request)

    assert db.load_facts() == [{
        "id": 11,
        "statement": "Kigali is the capital.",
        "topic": "geography",
        "source": "Test Source",
        "homepage": "https://example.test",
        "reliability": 0.9,
    }]


def test_save_result_uses_transactional_rpc_and_preserves_evidence(monkeypatch):
    _use_supabase(monkeypatch)
    calls = []

    def fake_request(method, path, body=None, headers=None):
        calls.append((method, path, body, headers))
        return b"123", {}

    monkeypatch.setattr(db, "_supabase_request", fake_request)
    claims = [{
        "claim": "Kigali is Rwanda's capital.",
        "check_score": 0.8,
        "verdict": "supported",
        "confidence": 0.9,
        "verification_label": "VERIFIED",
        "evidence_sufficiency": {"status": "sufficient"},
        "context_findings": [{
            "title": "Review",
            "publisher": "Publisher",
            "rating": "Accurate",
            "url": "https://review.example.test",
            "source": "Google Fact Check",
        }],
        "evidence": [
            {
                "fact_id": 11,
                "similarity": 0.9,
                "entail": 0.95,
                "contradict": 0.01,
                "neutral": 0.04,
            },
            {
                "fact_id": None,
                "title": "Article",
                "source": "Publisher",
                "homepage": "https://article.example.test",
                "content": "Evidence excerpt",
                "similarity": 0.8,
                "reliability": 0.6,
                "entail": 0.8,
                "contradict": 0.1,
                "neutral": 0.1,
            },
        ],
    }]

    assert db.save_result("Submitted text", "lite", claims) == 123
    assert len(calls) == 1
    method, path, body, _headers = calls[0]
    assert (method, path) == ("POST", "rpc/save_ukuri_submission")
    assert body["p_raw_text"] == "Submitted text"
    saved_claim = body["p_claims"][0]
    assert saved_claim["context_findings"][0]["publisher"] == "Publisher"
    assert saved_claim["evidence"][0]["fact_id"] == 11
    assert saved_claim["evidence"][1]["url"] == "https://article.example.test"
    json.dumps(body)


def test_add_fact_uses_supabase_rpc(monkeypatch):
    _use_supabase(monkeypatch)
    calls = []

    def fake_request(method, path, body=None, headers=None):
        calls.append((method, path, body))
        return b'"added"', {}

    monkeypatch.setattr(db, "_supabase_request", fake_request)

    assert db.add_fact("Test Source", "geography", "A test fact.") == "added"
    assert calls == [(
        "POST",
        "rpc/add_ukuri_fact",
        {
            "p_source": "Test Source",
            "p_topic": "geography",
            "p_statement": "A test fact.",
        },
    )]


def test_recent_claims_includes_context_findings(monkeypatch):
    _use_supabase(monkeypatch)

    def fake_request(_method, path, body=None, headers=None):
        if path.startswith("claims?"):
            return (
                b'[{"id":25,"claim_text":"A claim","verdict":"unclear",'
                b'"confidence":0.4,"verification_label":"UNVERIFIED",'
                b'"evidence_sufficiency":"insufficient","submission_id":9}]',
                {},
            )
        if path.startswith("claim_context_findings?"):
            return (
                b'[{"claim_id":25,"title":"Review","publisher":"Publisher",'
                b'"rating":"Out of context","url":"https://review.example.test",'
                b'"source":"Google Fact Check"}]',
                {},
            )
        raise AssertionError(f"Unexpected Supabase request: {path}")

    monkeypatch.setattr(db, "_supabase_request", fake_request)

    recent = db.recent_claims(1)

    assert recent[0]["id"] == 25
    assert recent[0]["context_findings"] == [{
        "title": "Review",
        "publisher": "Publisher",
        "rating": "Out of context",
        "url": "https://review.example.test",
        "source": "Google Fact Check",
    }]


def test_supabase_claim_statistics_are_returned_as_mappings(monkeypatch):
    _use_supabase(monkeypatch)
    result = {
        "verdicts": {"supported": 4, "unclear": 2},
        "verification_labels": {"VERIFIED": 3, "UNVERIFIED": 3},
    }
    monkeypatch.setattr(
        db,
        "_supabase_request",
        lambda *_args, **_kwargs: (json.dumps(result).encode("utf-8"), {}),
    )

    assert db.stats() == result["verdicts"]
    assert db.verification_stats() == result["verification_labels"]
