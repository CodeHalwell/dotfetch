"""PGVectorStore index choice and per-query search settings, without a database.

The recall itself is checked against a real PostgreSQL in
tests/integration/test_pgvector_recall.py.
"""

from __future__ import annotations

from typing import Any

import pytest

from dotfetch.adapters.vector_stores.remote import (
    _parse_version,
    _pg_identifier,
)


class _FakeConn:
    """Answers the two lookups ``_ensure_vector_index`` makes and records SQL."""

    def __init__(self, version: str | None, indexdef: str | None = None) -> None:
        self.version = version
        self.indexdef = indexdef
        self.executed: list[str] = []

    async def fetchval(self, query: str, *args: Any) -> Any:
        if "pg_extension" in query:
            return self.version
        return self.indexdef

    async def execute(self, query: str, *args: Any) -> None:
        self.executed.append(" ".join(query.split()))


def _store(dimension: int = 64):
    pytest.importorskip("asyncpg")
    from dotfetch.adapters.vector_stores.remote import PGVectorStore

    return PGVectorStore(url="postgresql://unused", table_name="tools", dimension=dimension)


@pytest.mark.parametrize(
    ("raw", "parsed"),
    [
        ("0.8.1", (0, 8, 1)),
        ("0.5.0", (0, 5, 0)),
        ("0.7", (0, 7, 0)),
        ("1.0.0-beta", (1, 0, 0)),
        (None, (0, 0, 0)),
        ("", (0, 0, 0)),
    ],
)
def test_parse_version(raw: str | None, parsed: tuple[int, int, int]) -> None:
    assert _parse_version(raw) == parsed


def test_pg_identifier_truncates_to_63_bytes() -> None:
    assert _pg_identifier("short_idx") == "short_idx"
    assert _pg_identifier("t" * 70) == "t" * 63


async def test_hnsw_index_is_built_on_a_current_pgvector() -> None:
    store = _store()
    conn = _FakeConn("0.8.0")
    await store._ensure_vector_index(conn)
    assert store._hnsw and store._iterative_scan
    assert any("USING hnsw" in sql for sql in conn.executed)
    assert not any("ivfflat" in sql.lower() for sql in conn.executed)


async def test_an_ivfflat_index_is_dropped_and_rebuilt() -> None:
    store = _store()
    conn = _FakeConn(
        "0.6.0",
        indexdef="CREATE INDEX tools_embedding_idx ON public.tools USING ivfflat (embedding)",
    )
    await store._ensure_vector_index(conn)
    assert conn.executed[0] == 'DROP INDEX IF EXISTS "tools_embedding_idx"'
    assert "USING hnsw" in conn.executed[1]
    assert store._hnsw and not store._iterative_scan


@pytest.mark.parametrize(("version", "dimension"), [("0.4.4", 64), ("0.8.0", 3072)])
async def test_no_index_when_hnsw_cannot_be_used(version: str, dimension: int) -> None:
    """Old pgvector, or more than 2,000 dimensions: searches stay exact."""
    store = _store(dimension)
    conn = _FakeConn(version)
    await store._ensure_vector_index(conn)
    assert not store._hnsw
    assert conn.executed == []


async def test_search_options_raise_ef_search_and_keep_scanning() -> None:
    store = _store()
    store._hnsw, store._iterative_scan = True, True
    conn = _FakeConn("0.8.0")
    await store._set_search_options(conn, size=150, filtered=True)
    assert conn.executed == [
        "SET LOCAL hnsw.ef_search = 150",
        "SET LOCAL hnsw.iterative_scan = strict_order",
    ]


async def test_search_options_skip_the_index_for_filters_on_old_pgvector() -> None:
    store = _store()
    store._hnsw, store._iterative_scan = True, False
    conn = _FakeConn("0.6.0")
    await store._set_search_options(conn, size=5, filtered=True)
    assert conn.executed == [
        "SET LOCAL hnsw.ef_search = 40",
        "SET LOCAL enable_indexscan = off",
    ]

    unfiltered = _FakeConn("0.6.0")
    await store._set_search_options(unfiltered, size=5, filtered=False)
    assert unfiltered.executed == ["SET LOCAL hnsw.ef_search = 40"]


async def test_search_options_do_nothing_without_an_index() -> None:
    store = _store()
    conn = _FakeConn("0.4.0")
    await store._set_search_options(conn, size=500, filtered=True)
    assert conn.executed == []
