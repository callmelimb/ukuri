-- Ukuri database schema (SQLite)
PRAGMA foreign_keys = ON;

-- Who we trust. reliability is a 0-1 weight we multiply evidence by.
CREATE TABLE IF NOT EXISTS sources (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    homepage    TEXT,
    reliability REAL NOT NULL DEFAULT 0.85 CHECK (reliability BETWEEN 0 AND 1)
);

-- The knowledge base: short, checkable statements taken from trusted sources.
CREATE TABLE IF NOT EXISTS kb_facts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    topic     TEXT,
    statement TEXT NOT NULL UNIQUE,
    added_on  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_facts_topic ON kb_facts(topic);

-- Every piece of text a user pastes in.
CREATE TABLE IF NOT EXISTS submissions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_text   TEXT NOT NULL,
    engine     TEXT NOT NULL,          -- 'neural' or 'lite'
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Check-worthy sentences pulled out of a submission.
CREATE TABLE IF NOT EXISTS claims (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id INTEGER NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
    claim_text    TEXT NOT NULL,
    check_score   REAL NOT NULL,       -- how check-worthy the sentence looked
    verdict       TEXT NOT NULL CHECK (verdict IN ('supported','refuted','unclear')),
    confidence    REAL NOT NULL,
    verification_label TEXT NOT NULL DEFAULT 'UNVERIFIED'
        CHECK (verification_label IN ('VERIFIED','FALSE','MISLEADING','UNVERIFIED')),
    evidence_sufficiency TEXT NOT NULL DEFAULT 'unknown'
        CHECK (evidence_sufficiency IN ('sufficient','insufficient','conflicting','unknown'))
);
CREATE INDEX IF NOT EXISTS idx_claims_submission ON claims(submission_id);

-- Which facts were used for which claim, and what the NLI step said about them.
CREATE TABLE IF NOT EXISTS claim_evidence (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id   INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    fact_id    INTEGER NOT NULL REFERENCES kb_facts(id),
    similarity REAL NOT NULL,
    entail     REAL NOT NULL,
    contradict REAL NOT NULL,
    neutral    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evidence_claim ON claim_evidence(claim_id);

-- Web search evidence is stored separately because it has no local kb_facts id.
CREATE TABLE IF NOT EXISTS web_claim_evidence (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id   INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    source     TEXT NOT NULL,
    url        TEXT NOT NULL,
    excerpt    TEXT NOT NULL,
    similarity REAL NOT NULL,
    reliability REAL NOT NULL,
    entail     REAL NOT NULL,
    contradict REAL NOT NULL,
    neutral    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_web_evidence_claim ON web_claim_evidence(claim_id);

-- Published context reviews that contributed to a MISLEADING label.
CREATE TABLE IF NOT EXISTS claim_context_findings (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id  INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    title     TEXT NOT NULL,
    publisher TEXT NOT NULL,
    rating    TEXT NOT NULL,
    url       TEXT NOT NULL,
    source    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_context_findings_claim ON claim_context_findings(claim_id);
