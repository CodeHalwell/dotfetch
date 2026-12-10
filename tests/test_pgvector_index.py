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

    def __init__(self, version: str | None, method: str | None = None) -> None:
        self.version = version
        self.method = method
        self.executed: list[str] = []

    async def fetchval(self, query: str, *args: Any) -> Any:
        assert "pg_extension" in query
        return self.version

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        assert "to_regclass($1)" in query
        assert "pg_am" in query
        if self.method is None:
            return None
        return {"method": self.method, "schema": "tenant_a"}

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
        method="ivfflat",
    )
    await store._ensure_vector_index(conn)
    assert conn.executed[0] == 'DROP INDEX IF EXISTS "tenant_a"."tools_embedding_idx"'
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
        "SET LOCAL hnsw.ef_search = 150; SET LOCAL hnsw.iterative_scan = strict_order"
    ]

    unfiltered = _FakeConn("0.8.0")
    await store._set_search_options(unfiltered, size=10, filtered=False)
    assert unfiltered.executed == ["SET LOCAL hnsw.ef_search = 40"]

    huge = _FakeConn("0.8.0")
    await store._set_search_options(huge, size=5000, filtered=False)
    assert huge.executed == [
        "SET LOCAL hnsw.ef_search = 1000; SET LOCAL hnsw.iterative_scan = strict_order"
    ]


async def test_search_options_skip_the_index_for_filters_on_old_pgvector() -> None:
    store = _store()
    store._hnsw, store._iterative_scan = True, False
    conn = _FakeConn("0.6.0")
    await store._set_search_options(conn, size=5, filtered=True)
    assert conn.executed == ["SET LOCAL hnsw.ef_search = 40; SET LOCAL enable_indexscan = off"]

    unfiltered = _FakeConn("0.6.0")
    await store._set_search_options(unfiltered, size=5, filtered=False)
    assert unfiltered.executed == ["SET LOCAL hnsw.ef_search = 40"]

    huge = _FakeConn("0.6.0")
    await store._set_search_options(huge, size=5000, filtered=False)
    assert huge.executed == ["SET LOCAL hnsw.ef_search = 1000; SET LOCAL enable_indexscan = off"]


async def test_search_options_do_nothing_without_an_index() -> None:
    store = _store()
    conn = _FakeConn("0.4.0")
    await store._set_search_options(conn, size=500, filtered=True)
    assert conn.executed == []


class _Transaction:
    def __init__(self, conn: _SearchConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> None:
        self.conn.in_transaction = True

    async def __aexit__(self, *exc: Any) -> bool:
        self.conn.in_transaction = False
        return False


class _SearchConn:
    """Records whether settings and the query run inside one transaction."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.in_transaction = False
        self.log: list[tuple[str, bool]] = []

    def transaction(self) -> _Transaction:
        return _Transaction(self)

    async def execute(self, sql: str, *args: Any) -> None:
        self.log.append((sql, self.in_transaction))

    async def fetch(self, sql: str, embedding: str, size: int, *rest: Any) -> list[Any]:
        self.log.append(("fetch", self.in_transaction))
        return self.rows[:size]


class _Acquire:
    def __init__(self, conn: _SearchConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> _SearchConn:
        return self.conn

    async def __aexit__(self, *exc: Any) -> bool:
        return False


async def test_search_applies_settings_in_the_same_transaction_as_the_query() -> None:
    """SET LOCAL only lasts to the end of its transaction, so the query must share it."""
    import types

    from dotfetch.schema.tool import ToolDefinition

    tool = ToolDefinition(
        name="lookup",
        namespace="small",
        description="Look something up",
        parameters_schema={"type": "object", "properties": {}},
    )
    conn = _SearchConn([{"tool_json": tool.model_dump_json(), "similarity": 0.9}])
    store = _store()
    store._hnsw, store._iterative_scan = True, True
    store._pool = types.SimpleNamespace(acquire=lambda: _Acquire(conn))

    async def ready() -> None:
        return None

    store.initialize = ready  # type: ignore[method-assign]
    results = await store.search([0.1] * 64, limit=3, filters={"namespace": ["small"]})

    assert [t.name for t, _ in results] == ["lookup"]
    assert conn.log == [
        ("SET LOCAL hnsw.ef_search = 40; SET LOCAL hnsw.iterative_scan = strict_order", True),
        ("fetch", True),
    ]


async def test_dropping_ivfflat_without_an_hnsw_replacement_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """On old pgvector the broken IVFFlat index goes, and the downgrade to exact search is loud."""
    store = _store()
    conn = _FakeConn(
        "0.4.4",
        method="ivfflat",
    )
    with caplog.at_level("WARNING", logger="dotfetch.adapters.vector_stores.remote"):
        await store._ensure_vector_index(conn)
    assert conn.executed == ['DROP INDEX IF EXISTS "tenant_a"."tools_embedding_idx"']
    assert not store._hnsw
    assert any("searches are now exact" in r.getMessage() for r in caplog.records)


async def test_an_existing_hnsw_index_is_kept() -> None:
    """Only the access method decides; an HNSW index is never rebuilt."""
    store = _store()
    conn = _FakeConn("0.8.0", method="hnsw")
    await store._ensure_vector_index(conn)
    assert not any(sql.startswith("DROP") for sql in conn.executed)
    assert store._hnsw
