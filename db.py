import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
DB_PATH = os.environ.get("UKURI_DB", str(ROOT / "ukuri.db"))
SUPABASE_TIMEOUT_SECONDS = 30
SUPABASE_PAGE_SIZE = 1000


class DatabaseError(RuntimeError):
    """The configured application database could not complete an operation."""


def _backend() -> Literal["sqlite", "supabase"]:
    load_dotenv(ROOT / ".env")
    configured = os.environ.get("UKURI_DATABASE_BACKEND", "").strip().lower()
    if configured:
        if configured not in {"sqlite", "supabase"}:
            raise DatabaseError(
                "UKURI_DATABASE_BACKEND must be either 'sqlite' or 'supabase'."
            )
        return configured
    if "UKURI_DB" in os.environ:
        return "sqlite"
    return "supabase"


def _supabase_config() -> tuple[str, str]:
    load_dotenv(ROOT / ".env")
    base_url = str(os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
    service_key = str(os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise DatabaseError(
            "Set SUPABASE_URL to the HTTPS project URL in the backend .env file."
        )
    if not service_key:
        raise DatabaseError(
            "Set SUPABASE_SERVICE_ROLE_KEY in the backend .env file."
        )
    return base_url, service_key


def _supabase_request(
    method: str,
    path: str,
    body: Any = None,
    headers: Mapping[str, str] | None = None,
) -> tuple[bytes, Any]:
    base_url, service_key = _supabase_config()
    request_headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Accept": "application/json",
        "User-Agent": "Ukuri-Flask-Backend/1.0",
    }
    if headers:
        request_headers.update(headers)
    data = (
        None
        if body is None
        else json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    request = Request(
        f"{base_url}/rest/v1/{path}",
        data=data,
        headers=request_headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=SUPABASE_TIMEOUT_SECONDS) as response:
            return response.read(), response.headers
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise DatabaseError(
                f"Supabase rejected the database request (HTTP {exc.code}); "
                "check the project URL, service-role key, schema, and grants."
            ) from exc
        raise DatabaseError(
            f"Supabase database request to {path.split('?', 1)[0]} "
            f"failed (HTTP {exc.code})."
        ) from exc
    except (URLError, TimeoutError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        raise DatabaseError(f"Could not reach Supabase: {reason}.") from exc


def _decode_json(response_body: bytes, operation: str) -> Any:
    try:
        return json.loads(response_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatabaseError(
            f"Supabase returned an invalid response while {operation}."
        ) from exc


def _supabase_rows(table: str, query: Mapping[str, str]) -> list[dict[str, Any]]:
    encoded_query = urlencode(query)
    rows = []
    offset = 0
    while True:
        response_body, _ = _supabase_request(
            "GET",
            f"{table}?{encoded_query}",
            headers={
                "Range": f"{offset}-{offset + SUPABASE_PAGE_SIZE - 1}",
                "Range-Unit": "items",
            },
        )
        page = _decode_json(response_body, f"reading {table}")
        if not isinstance(page, list):
            raise DatabaseError(f"Supabase returned an invalid {table} response.")
        rows.extend(page)
        if len(page) < SUPABASE_PAGE_SIZE:
            break
        offset += SUPABASE_PAGE_SIZE
    return rows


def _rpc_claim_stats() -> dict[str, Any]:
    response_body, _ = _supabase_request(
        "POST",
        "rpc/ukuri_claim_stats",
        body={},
        headers={"Content-Type": "application/json"},
    )
    result = _decode_json(response_body, "reading claim statistics")
    if not isinstance(result, dict):
        raise DatabaseError("Supabase returned invalid claim statistics.")
    verdicts = result.get("verdicts")
    labels = result.get("verification_labels")
    if not isinstance(verdicts, dict) or not isinstance(labels, dict):
        raise DatabaseError("Supabase returned incomplete claim statistics.")
    return result


def _open() -> sqlite3.Connection:
    if _backend() != "sqlite":
        raise DatabaseError(
            "Direct SQL connections are available only in SQLite mode."
        )
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    con = _open()
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    """Initialize SQLite or verify the configured Supabase backend."""
    if _backend() == "supabase":
        _rpc_claim_stats()
        return
    from seed_data import SOURCES, FACTS
    with connect() as con:
        with open(ROOT / "schema.sql", encoding="utf-8") as f:
            con.executescript(f.read())
        columns = {
            row["name"] for row in con.execute("PRAGMA table_info(claims)").fetchall()
        }
        added_verification_label = "verification_label" not in columns
        if added_verification_label:
            con.execute(
                """ALTER TABLE claims ADD COLUMN verification_label TEXT NOT NULL
                   DEFAULT 'UNVERIFIED'
                   CHECK (verification_label IN ('VERIFIED','FALSE','MISLEADING','UNVERIFIED'))"""
            )
        if "evidence_sufficiency" not in columns:
            con.execute(
                """ALTER TABLE claims ADD COLUMN evidence_sufficiency TEXT NOT NULL
                   DEFAULT 'unknown'
                   CHECK (evidence_sufficiency IN
                          ('sufficient','insufficient','conflicting','unknown'))"""
            )
        if added_verification_label:
            con.execute(
                """UPDATE claims SET verification_label = CASE verdict
                       WHEN 'supported' THEN 'VERIFIED'
                       WHEN 'refuted' THEN 'FALSE'
                       ELSE 'UNVERIFIED'
                   END"""
            )
        if con.execute("SELECT COUNT(*) FROM kb_facts").fetchone()[0] == 0:
            con.executemany("INSERT OR IGNORE INTO sources(name, homepage, reliability) VALUES (?,?,?)", SOURCES)
            for source, topic, statement in FACTS:
                sid = con.execute("SELECT id FROM sources WHERE name=?", (source,)).fetchone()["id"]
                con.execute("INSERT OR IGNORE INTO kb_facts(source_id, topic, statement) VALUES (?,?,?)",
                            (sid, topic, statement))


def load_facts() -> list[dict[str, Any]]:
    if _backend() == "supabase":
        facts = _supabase_rows(
            "kb_facts",
            {"select": "id,source_id,statement,topic", "order": "id.asc"},
        )
        sources = _supabase_rows(
            "sources",
            {"select": "id,name,homepage,reliability", "order": "id.asc"},
        )
        source_by_id = {source["id"]: source for source in sources}
        result = []
        for fact in facts:
            source = source_by_id.get(fact["source_id"])
            if source is None:
                raise DatabaseError(
                    f"Knowledge-base fact {fact['id']} references a missing source."
                )
            result.append({
                "id": fact["id"],
                "statement": fact["statement"],
                "topic": fact["topic"],
                "source": source["name"],
                "homepage": source["homepage"],
                "reliability": source["reliability"],
            })
        return result
    with connect() as con:
        rows = con.execute(
            """SELECT f.id, f.statement, f.topic, s.name AS source, s.homepage, s.reliability
               FROM kb_facts f JOIN sources s ON s.id = f.source_id"""
        ).fetchall()
    return [dict(r) for r in rows]


def add_fact(
    source: str,
    topic: str,
    statement: str,
) -> Literal["added", "exists", "unknown_source"]:
    """Add a fact and return 'added', 'exists', or 'unknown_source'."""
    if _backend() == "supabase":
        response_body, _ = _supabase_request(
            "POST",
            "rpc/add_ukuri_fact",
            body={
                "p_source": source,
                "p_topic": topic,
                "p_statement": statement,
            },
            headers={"Content-Type": "application/json"},
        )
        result = _decode_json(response_body, "adding a knowledge-base fact")
        if not isinstance(result, str) or result not in {
            "added", "exists", "unknown_source"
        }:
            raise DatabaseError("Supabase returned an invalid add-fact result.")
        return result
    with connect() as con:
        row = con.execute(
            "SELECT id FROM sources WHERE name=?",
            (source,),
        ).fetchone()
        if row is None:
            return "unknown_source"
        cursor = con.execute(
            """INSERT OR IGNORE INTO kb_facts(source_id, topic, statement)
               VALUES (?,?,?)""",
            (row["id"], topic, statement),
        )
        return "added" if cursor.rowcount else "exists"


def save_result(
    text: str,
    engine: str,
    claims: Sequence[Mapping[str, Any]],
) -> int | None:
    """claims: list of dicts from pipeline.run(). Returns the submission id."""
    if _backend() == "supabase":
        payload_claims = []
        for claim in claims:
            payload_claims.append({
                "claim": claim["claim"],
                "check_score": claim["check_score"],
                "verdict": claim["verdict"],
                "confidence": claim["confidence"],
                "verification_label": claim.get(
                    "verification_label", "UNVERIFIED"
                ),
                "evidence_sufficiency": claim.get(
                    "evidence_sufficiency", {}
                ).get("status", "unknown"),
                "context_findings": [
                    {
                        "title": finding.get("title") or finding["rating"],
                        "publisher": finding["publisher"],
                        "rating": finding["rating"],
                        "url": finding["url"],
                        "source": finding["source"],
                    }
                    for finding in claim.get("context_findings", [])
                ],
                "evidence": [
                    {
                        "fact_id": evidence.get("fact_id"),
                        "title": evidence.get("title"),
                        "source": evidence.get("source"),
                        "url": evidence.get("homepage"),
                        "excerpt": evidence.get("content"),
                        "similarity": evidence["similarity"],
                        "reliability": evidence.get("reliability"),
                        "entail": evidence["entail"],
                        "contradict": evidence["contradict"],
                        "neutral": evidence["neutral"],
                    }
                    for evidence in claim["evidence"]
                ],
            })
        response_body, _ = _supabase_request(
            "POST",
            "rpc/save_ukuri_submission",
            body={
                "p_raw_text": text,
                "p_engine": engine,
                "p_claims": payload_claims,
            },
            headers={"Content-Type": "application/json"},
        )
        result = _decode_json(response_body, "saving a submission")
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        if isinstance(result, dict):
            result = result.get("submission_id")
        if isinstance(result, bool) or not isinstance(result, int):
            raise DatabaseError("Supabase returned an invalid submission ID.")
        return result
    with connect() as con:
        cur = con.execute("INSERT INTO submissions(raw_text, engine) VALUES (?,?)", (text, engine))
        sub_id = cur.lastrowid
        for c in claims:
            cc = con.execute(
                """INSERT INTO claims(
                       submission_id, claim_text, check_score, verdict, confidence,
                       verification_label, evidence_sufficiency
                   ) VALUES (?,?,?,?,?,?,?)""",
                (
                    sub_id,
                    c["claim"],
                    c["check_score"],
                    c["verdict"],
                    c["confidence"],
                    c.get("verification_label", "UNVERIFIED"),
                    c.get("evidence_sufficiency", {}).get("status", "unknown"),
                ))
            for finding in c.get("context_findings", []):
                con.execute(
                    """INSERT INTO claim_context_findings(
                           claim_id, title, publisher, rating, url, source
                       ) VALUES (?,?,?,?,?,?)""",
                    (
                        cc.lastrowid,
                        finding.get("title") or finding["rating"],
                        finding["publisher"],
                        finding["rating"],
                        finding["url"],
                        finding["source"],
                    ),
                )
            for e in c["evidence"]:
                    if e.get("fact_id") is None:
                        con.execute(
                            """INSERT INTO web_claim_evidence(
                                   claim_id, title, source, url, excerpt, similarity, reliability,
                                   entail, contradict, neutral
                               ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                            (cc.lastrowid, e["title"], e["source"], e["homepage"], e["content"],
                             e["similarity"], e["reliability"], e["entail"], e["contradict"], e["neutral"]))
                    else:
                        con.execute(
                            """INSERT INTO claim_evidence(claim_id, fact_id, similarity, entail, contradict, neutral)
                               VALUES (?,?,?,?,?,?)""",
                            (cc.lastrowid, e["fact_id"], e["similarity"], e["entail"],
                             e["contradict"], e["neutral"]))
    return sub_id


def recent_claims(limit: int = 12) -> list[dict[str, Any]]:
    if _backend() == "supabase":
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer.")
        rows = _supabase_rows(
            "claims",
            {
                "select": (
                    "id,claim_text,verdict,confidence,verification_label,"
                    "evidence_sufficiency,submission_id"
                ),
                "order": "id.desc",
                "limit": str(limit),
            },
        )
        if not rows:
            return rows
        claim_ids = ",".join(str(row["id"]) for row in rows)
        findings = _supabase_rows(
            "claim_context_findings",
            {
                "select": "claim_id,title,publisher,rating,url,source",
                "claim_id": f"in.({claim_ids})",
                "order": "id.asc",
            },
        )
        by_claim = {}
        for finding in findings:
            by_claim.setdefault(finding["claim_id"], []).append({
                key: finding[key]
                for key in ("title", "publisher", "rating", "url", "source")
            })
        for row in rows:
            row["context_findings"] = by_claim.get(row["id"], [])
        return rows
    with connect() as con:
        rows = con.execute(
            """SELECT id, claim_text, verdict, confidence, verification_label,
                      evidence_sufficiency, submission_id
               FROM claims ORDER BY id DESC LIMIT ?""",
            (limit,)).fetchall()
        recent = [dict(row) for row in rows]
        if not recent:
            return recent
        placeholders = ",".join("?" for _ in recent)
        findings = con.execute(
            f"""SELECT claim_id, title, publisher, rating, url, source
                FROM claim_context_findings
                WHERE claim_id IN ({placeholders})
                ORDER BY id""",
            [row["id"] for row in recent],
        ).fetchall()
    by_claim = {}
    for finding in findings:
        by_claim.setdefault(finding["claim_id"], []).append({
            key: finding[key]
            for key in ("title", "publisher", "rating", "url", "source")
        })
    for row in recent:
        row["context_findings"] = by_claim.get(row["id"], [])
    return recent


def stats() -> dict[str, int]:
    if _backend() == "supabase":
        return _rpc_claim_stats()["verdicts"]
    with connect() as con:
        rows = con.execute("SELECT verdict, COUNT(*) n FROM claims GROUP BY verdict").fetchall()
    return {r["verdict"]: r["n"] for r in rows}


def verification_stats() -> dict[str, int]:
    if _backend() == "supabase":
        return _rpc_claim_stats()["verification_labels"]
    with connect() as con:
        rows = con.execute(
            "SELECT verification_label, COUNT(*) n FROM claims GROUP BY verification_label"
        ).fetchall()
    return {r["verification_label"]: r["n"] for r in rows}
