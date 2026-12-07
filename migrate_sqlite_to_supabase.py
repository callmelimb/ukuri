"""Copy Ukuri SQLite records into an already-created Supabase schema."""

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
DEFAULT_SQLITE_PATH = ROOT / "ukuri.db"
BATCH_SIZE = 200
TABLES = (
    "sources",
    "kb_facts",
    "submissions",
    "claims",
    "claim_evidence",
    "web_claim_evidence",
    "claim_context_findings",
)
IDENTITY_TABLES = TABLES
TIMEOUT_SECONDS = 30


class MigrationError(RuntimeError):
    """The SQLite-to-Supabase transfer could not safely complete."""


def _read_sqlite(sqlite_path):
    path = Path(sqlite_path)
    if not path.is_file():
        raise MigrationError(f"SQLite database file does not exist: {path}")
    try:
        connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise MigrationError(f"SQLite integrity check failed: {integrity}")
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        if foreign_key_errors:
            raise MigrationError(
                f"SQLite has {len(foreign_key_errors)} foreign-key integrity error(s)."
            )
        available = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        missing = set(TABLES) - available
        if missing:
            raise MigrationError(
                f"SQLite database is missing required tables: {sorted(missing)}"
            )
        rows_by_table = {}
        for table in TABLES:
            rows = connection.execute(
                f'SELECT * FROM "{table}" ORDER BY id'
            ).fetchall()
            rows_by_table[table] = [dict(row) for row in rows]
        return rows_by_table
    except sqlite3.Error as exc:
        raise MigrationError(f"Could not read the SQLite database: {exc}") from exc
    finally:
        if "connection" in locals():
            connection.close()


def _configuration():
    load_dotenv(ROOT / ".env")
    base_url = str(os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
    service_key = str(os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    parsed = urlsplit(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise MigrationError(
            "Set SUPABASE_URL to the HTTPS project API URL in the backend .env file."
        )
    if not service_key:
        raise MigrationError(
            "Set SUPABASE_SERVICE_ROLE_KEY in the backend .env file."
        )
    return base_url, service_key


def _request(base_url, service_key, method, path, body=None, headers=None):
    request_headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "User-Agent": "Ukuri-SQLite-Migration/1.0",
    }
    if headers:
        request_headers.update(headers)
    data = None if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")
    request = Request(
        f"{base_url}/rest/v1/{path}",
        data=data,
        headers=request_headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            response_body = response.read()
            response_headers = response.headers
    except HTTPError as exc:
        if exc.code in {401, 403}:
            raise MigrationError(
                f"Supabase denied the migration request (HTTP {exc.code}); "
                "check the project URL, service-role key, schema, and grants."
            ) from exc
        raise MigrationError(
            f"Supabase migration request failed with HTTP {exc.code}."
        ) from exc
    except (URLError, TimeoutError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        raise MigrationError(f"Could not reach Supabase: {reason}.") from exc
    return response_body, response_headers


def _supabase_count(base_url, service_key, table):
    query = urlencode({"select": "id", "limit": "1"})
    _, headers = _request(
        base_url,
        service_key,
        "GET",
        f"{table}?{query}",
        headers={"Prefer": "count=exact", "Range": "0-0"},
    )
    content_range = headers.get("Content-Range", "")
    match = re.fullmatch(r"(?:\d+-\d+|\*)/(\d+|\*)", content_range)
    if not match or match.group(1) == "*":
        raise MigrationError(
            f"Supabase did not return an exact row count for {table}."
        )
    return int(match.group(1))


def _insert_batches(base_url, service_key, table, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        _request(
            base_url,
            service_key,
            "POST",
            f"{table}?on_conflict=id",
            body=batch,
            headers={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
        )


def migrate(sqlite_path, dry_run=False, resume=False):
    rows_by_table = _read_sqlite(sqlite_path)
    source_counts = {
        table: len(rows_by_table[table])
        for table in TABLES
    }
    if dry_run:
        return {
            "mode": "dry-run",
            "sqlite_path": str(Path(sqlite_path).resolve()),
            "source_counts": source_counts,
            "total_rows": sum(source_counts.values()),
            "destination_touched": False,
        }

    base_url, service_key = _configuration()
    destination_before = {
        table: _supabase_count(base_url, service_key, table)
        for table in TABLES
    }
    if not resume and any(destination_before.values()):
        raise MigrationError(
            "Supabase tables are not empty. No data was written. If a previous "
            "migration attempt was interrupted, rerun with --resume. Otherwise "
            "inspect the destination before proceeding."
        )

    for table in TABLES:
        _insert_batches(base_url, service_key, table, rows_by_table[table])

    _request(
        base_url,
        service_key,
        "POST",
        "rpc/reset_ukuri_identity_sequences",
        body={},
        headers={"Content-Type": "application/json"},
    )

    destination_after = {
        table: _supabase_count(base_url, service_key, table)
        for table in TABLES
    }
    if destination_after != source_counts:
        raise MigrationError(
            "Post-migration row counts do not match. "
            f"SQLite={source_counts}; Supabase={destination_after}."
        )
    return {
        "mode": "migration",
        "source_counts": source_counts,
        "destination_counts": destination_after,
        "total_rows": sum(source_counts.values()),
        "counts_match": True,
        "sqlite_preserved": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Copy existing Ukuri SQLite rows into Supabase/PostgreSQL."
    )
    parser.add_argument(
        "--sqlite-path",
        default=str(DEFAULT_SQLITE_PATH),
        help="Path to ukuri.db (defaults to the project database).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check SQLite integrity and show table counts without contacting Supabase.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted transfer using ID-based upserts.",
    )
    args = parser.parse_args(argv)
    try:
        result = migrate(args.sqlite_path, dry_run=args.dry_run, resume=args.resume)
    except MigrationError as exc:
        print(f"Migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
