"""Recall of PGVectorStore's vector index against an exact search.

The store used to build an IVFFlat index with 100 lists on its empty table,
so later rows sat in untrained lists and searches came back short or empty.
These tests compare the index's answers with a brute-force cosine ranking.

Needs a PostgreSQL with pgvector (see tests/docker-compose.test.yml). Run with:
    pytest -m integration tests/integration/test_pgvector_recall.py
"""

from __future__ import annotations

import math
import random

import pytest

from dotfetch.schema.tool import ToolDefinition

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

DIMENSION = 32


def _vectors(count: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(DIMENSION)] for _ in range(count)]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def _exact_top(query: list[float], rows: list[tuple[str, list[float]]], limit: int) -> list[str]:
    ranked = sorted(rows, key=lambda row: _cosine(query, row[1]), reverse=True)
    return [name for name, _ in ranked[:limit]]


def _tools(count: int, namespace: str = "default", prefix: str = "tool") -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name=f"{prefix}_{i}",
            namespace=namespace,
            description=f"Test tool number {i}",
            parameters_schema={"type": "object", "properties": {}},
        )
        for i in range(count)
    ]


async def _fresh_store(url: str, table: str):
    asyncpg = pytest.importorskip("asyncpg")
    from dotfetch.adapters.vector_stores.remote import PGVectorStore

    conn = await asyncpg.connect(url)
    try:
        await conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        await conn.execute(f'DROP TABLE IF EXISTS "{table}__meta"')
    finally:
        await conn.close()
    return PGVectorStore(url=url, table_name=table, dimension=DIMENSION)


async def _index_method(url: str, table: str) -> str | None:
    import asyncpg

    conn = await asyncpg.connect(url)
    try:
        return await conn.fetchval(
            "SELECT am.amname FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_am am ON am.oid = c.relam "
            "WHERE c.relname = $1",
            f"{table}_embedding_idx",
        )
    finally:
        await conn.close()


async def test_search_matches_exact_ranking_after_rows_are_added(pgvector_url: str) -> None:
    """Rows added after the index was built are all reachable."""
    store = await _fresh_store(pgvector_url, "recall_after_build")
    await store.initialize()
    try:
        tools = _tools(300)
        vectors = _vectors(300, seed=1)
        assert await store.add_tools(tools, vectors) == 300
        assert await _index_method(pgvector_url, "recall_after_build") == "hnsw"

        rows = [(t.name, v) for t, v in zip(tools, vectors)]
        hits = 0
        total = 0
        for query in _vectors(20, seed=2):
            results = await store.search(query_vector=query, limit=10)
            assert len(results) == 10
            expected = set(_exact_top(query, rows, 10))
            hits += len(expected & {t.name for t, _ in results})
            total += 10
        assert hits / total >= 0.95
    finally:
        await store.close()


async def test_limit_above_the_default_ef_search_is_filled(pgvector_url: str) -> None:
    """HNSW returns 40 rows by default; a larger limit still gets all it asked for."""
    store = await _fresh_store(pgvector_url, "recall_large_limit")
    await store.initialize()
    try:
        tools = _tools(200)
        await store.add_tools(tools, _vectors(200, seed=3))
        results = await store.search(query_vector=_vectors(1, seed=4)[0], limit=150)
        assert len(results) == 150
    finally:
        await store.close()


async def test_small_namespace_in_a_large_table_is_found(pgvector_url: str) -> None:
    """A namespace filter applied after the index scan must not starve the result."""
    store = await _fresh_store(pgvector_url, "recall_namespace")
    await store.initialize()
    try:
        big = _tools(400, namespace="big", prefix="big")
        small = _tools(5, namespace="small", prefix="small")
        await store.add_tools(big, _vectors(400, seed=5))
        small_vectors = _vectors(5, seed=6)
        await store.add_tools(small, small_vectors)

        query = _vectors(1, seed=7)[0]
        results = await store.search(query_vector=query, limit=5, filters={"namespace": ["small"]})
        assert {t.name for t, _ in results} == {t.name for t in small}
        rows = [(t.name, v) for t, v in zip(small, small_vectors)]
        assert [t.name for t, _ in results] == _exact_top(query, rows, 5)
    finally:
        await store.close()


async def test_an_old_ivfflat_index_is_replaced(pgvector_url: str) -> None:
    """A table set up by an older version gets its IVFFlat index rebuilt as HNSW."""
    import asyncpg

    table = "recall_migrate"
    store = await _fresh_store(pgvector_url, table)
    await store.initialize()
    await store.close()

    conn = await asyncpg.connect(pgvector_url)
    try:
        await conn.execute(f'DROP INDEX "{table}_embedding_idx"')
        await conn.execute(
            f'CREATE INDEX "{table}_embedding_idx" ON "{table}" '
            "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
        )
    finally:
        await conn.close()
    assert await _index_method(pgvector_url, table) == "ivfflat"

    from dotfetch.adapters.vector_stores.remote import PGVectorStore

    upgraded = PGVectorStore(url=pgvector_url, table_name=table, dimension=DIMENSION)
    await upgraded.initialize()
    try:
        assert await _index_method(pgvector_url, table) == "hnsw"
        tools = _tools(50)
        await upgraded.add_tools(tools, _vectors(50, seed=8))
        results = await upgraded.search(query_vector=_vectors(1, seed=9)[0], limit=10)
        assert len(results) == 10
    finally:
        await upgraded.close()


async def test_initialize_is_idempotent_and_safe_to_run_concurrently(pgvector_url: str) -> None:
    """Re-initialising keeps the HNSW index; parallel first runs do not collide."""
    import asyncio

    from dotfetch.adapters.vector_stores.remote import PGVectorStore

    table = "recall_concurrent"
    await _fresh_store(pgvector_url, table)
    stores = [
        PGVectorStore(url=pgvector_url, table_name=table, dimension=DIMENSION) for _ in range(4)
    ]
    try:
        await asyncio.gather(*(store.initialize() for store in stores))
        assert await _index_method(pgvector_url, table) == "hnsw"

        again = PGVectorStore(url=pgvector_url, table_name=table, dimension=DIMENSION)
        await again.initialize()
        await again.close()
        assert await _index_method(pgvector_url, table) == "hnsw"
    finally:
        for store in stores:
            await store.close()


async def test_a_table_named_like_ivfflat_keeps_its_hnsw_index(pgvector_url: str) -> None:
    """The index is not rebuilt on every start because "ivfflat" is in the table name."""
    import asyncpg

    from dotfetch.adapters.vector_stores.remote import PGVectorStore

    table = "tools_ivfflat"
    store = await _fresh_store(pgvector_url, table)
    await store.initialize()
    await store.close()

    async def index_oid() -> int:
        conn = await asyncpg.connect(pgvector_url)
        try:
            return await conn.fetchval("SELECT to_regclass($1)::oid", f"{table}_embedding_idx")
        finally:
            await conn.close()

    before = await index_oid()
    again = PGVectorStore(url=pgvector_url, table_name=table, dimension=DIMENSION)
    await again.initialize()
    await again.close()
    assert await index_oid() == before
    assert await _index_method(pgvector_url, table) == "hnsw"
