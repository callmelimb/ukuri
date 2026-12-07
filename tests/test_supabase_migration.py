import sqlite3
from pathlib import Path

import pytest

import migrate_sqlite_to_supabase as migration


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sqlite_database(tmp_path):
    database_path = tmp_path / "ukuri.db"
    connection = sqlite3.connect(database_path)
    connection.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    connection.execute(
        "INSERT INTO sources (id, name, homepage, reliability) "
        "VALUES (7, 'Test Source', 'https://example.test', 0.9)"
    )
    connection.execute(
        "INSERT INTO kb_facts (id, source_id, topic, statement) "
        "VALUES (11, 7, 'topic', 'A test fact.')"
    )
    connection.commit()
    connection.close()
    return database_path


def test_dry_run_counts_rows_without_supabase_configuration(sqlite_database):
    result = migration.migrate(sqlite_database, dry_run=True)

    assert result["total_rows"] == 2
    assert result["source_counts"]["sources"] == 1
    assert result["source_counts"]["kb_facts"] == 1
    assert result["destination_touched"] is False


def test_nonempty_destination_refuses_to_write(sqlite_database, monkeypatch):
    monkeypatch.setattr(migration, "_configuration", lambda: ("https://example.test", "key"))
    monkeypatch.setattr(
        migration,
        "_supabase_count",
        lambda _url, _key, table: 1 if table == "sources" else 0,
    )
    insert_called = False

    def fail_if_inserted(*_args, **_kwargs):
        nonlocal insert_called
        insert_called = True

    monkeypatch.setattr(migration, "_insert_batches", fail_if_inserted)

    with pytest.raises(migration.MigrationError, match="tables are not empty"):
        migration.migrate(sqlite_database)

    assert insert_called is False


def test_migration_reports_count_mismatch(sqlite_database, monkeypatch):
    monkeypatch.setattr(migration, "_configuration", lambda: ("https://example.test", "key"))
    counts = {table: 0 for table in migration.TABLES}
    count_calls = 0

    def destination_count(_url, _key, table):
        nonlocal count_calls
        count_calls += 1
        if count_calls <= len(migration.TABLES):
            return 0
        return counts[table] + (1 if table == "claims" else 0)

    monkeypatch.setattr(
        migration,
        "_supabase_count",
        destination_count,
    )

    def insert_rows(_url, _key, table, rows):
        counts[table] += len(rows)

    monkeypatch.setattr(migration, "_insert_batches", insert_rows)
    monkeypatch.setattr(migration, "_request", lambda *_args, **_kwargs: (b"", {}))

    with pytest.raises(migration.MigrationError, match="row counts do not match"):
        migration.migrate(sqlite_database)
