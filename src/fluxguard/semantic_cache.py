import asyncio
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Protocol

import asyncpg
import structlog
from pgvector import Vector
from pgvector.asyncpg import register_vector

logger: structlog.stdlib.BoundLogger = structlog.get_logger("fluxguard.semantic_cache")

EMBEDDING_DIM: int = 256
DEFAULT_SIMILARITY_THRESHOLD: float = 0.94

_NON_ALNUM_PATTERN: re.Pattern[str] = re.compile(r"[^a-z0-9\s]")

DDL_CREATE_EXTENSION: str = "CREATE EXTENSION IF NOT EXISTS vector;"
DDL_CREATE_TABLE: str = (
    "CREATE TABLE IF NOT EXISTS semantic_cache ("
    "id BIGSERIAL PRIMARY KEY, "
    "tenant_id TEXT NOT NULL, "
    "model_name TEXT NOT NULL, "
    "prompt_hash TEXT NOT NULL, "
    "embedding vector(256) NOT NULL, "
    "response_payload JSONB NOT NULL, "
    "token_count_saved INTEGER NOT NULL DEFAULT 0, "
    "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
    ");"
)
DDL_CREATE_HNSW_INDEX: str = (
    "CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding_hnsw "
    "ON semantic_cache USING hnsw (embedding vector_cosine_ops);"
)
DDL_CREATE_TENANT_INDEX: str = (
    "CREATE INDEX IF NOT EXISTS idx_semantic_cache_tenant_model "
    "ON semantic_cache (tenant_id, model_name, prompt_hash);"
)

SQL_LOOKUP: str = (
    "SELECT "
    "tenant_id, "
    "model_name, "
    "prompt_hash, "
    "response_payload, "
    "token_count_saved, "
    "1 - (embedding <=> $1) AS similarity "
    "FROM semantic_cache "
    "WHERE tenant_id = $2 "
    "AND model_name = $3 "
    "AND (1 - (embedding <=> $1)) >= $4 "
    "ORDER BY embedding <=> $1 ASC "
    "LIMIT 1;"
)

SQL_INSERT: str = (
    "INSERT INTO semantic_cache ("
    "tenant_id, "
    "model_name, "
    "prompt_hash, "
    "embedding, "
    "response_payload, "
    "token_count_saved"
    ") VALUES ($1, $2, $3, $4, $5::jsonb, $6);"
)


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class LocalFeatureHashEmbedder:
    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim: int = dim

    def embed_sync(self, text: str) -> list[float]:
        normalized = _NON_ALNUM_PATTERN.sub(" ", text.lower())
        words = [word for word in normalized.split() if word]
        vector = [0.0] * self._dim
        if not words:
            return vector

        features: list[tuple[str, float]] = []
        for word in words:
            features.append((f"w:{word}", 3.0))
        for idx in range(len(words) - 1):
            features.append((f"b:{words[idx]}_{words[idx + 1]}", 1.0))
        joined = " ".join(words)
        for idx in range(max(0, len(joined) - 2)):
            features.append((f"c3:{joined[idx : idx + 3]}", 1.0))

        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vector[bucket] += sign * weight

        norm = math.sqrt(sum(val * val for val in vector))
        if norm == 0.0:
            return vector
        return [val / norm for val in vector]

    async def embed(self, text: str) -> list[float]:
        return self.embed_sync(text)


@dataclass(frozen=True, slots=True)
class CacheEntry:
    tenant_id: str
    model_name: str
    prompt_hash: str
    response_payload: dict[str, Any]
    token_count_saved: int
    similarity: float


@dataclass(frozen=True, slots=True)
class _MemoryCacheRow:
    tenant_id: str
    model_name: str
    prompt_hash: str
    embedding: list[float]
    response_payload: dict[str, Any]
    token_count_saved: int


def build_canonical_prompt(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text_items = [
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            text = " ".join(text_items)
        else:
            text = ""
        parts.append(f"{role}:{text.strip()}")
    return "\n".join(parts)


def compute_prompt_hash(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _normalize_asyncpg_dsn(dsn: str) -> str:
    if dsn.startswith("postgresql+asyncpg://"):
        return "postgresql://" + dsn[len("postgresql+asyncpg://") :]
    return dsn


class SemanticCache:
    def __init__(
        self,
        dsn: str | None = None,
        pool: asyncpg.Pool | None = None,
        embedder: EmbeddingProvider | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self._dsn: str | None = dsn
        self._pool: asyncpg.Pool | None = pool
        self._owns_pool: bool = pool is None
        self._embedder: EmbeddingProvider = embedder or LocalFeatureHashEmbedder()
        self._similarity_threshold: float = similarity_threshold
        self._use_memory: bool = pool is None and dsn is None
        self._memory_rows: list[_MemoryCacheRow] = []
        self._memory_lock: asyncio.Lock = asyncio.Lock()

    @property
    def using_memory_fallback(self) -> bool:
        return self._use_memory

    async def initialize(self) -> None:
        if self._pool is None and self._dsn is not None:
            normalized_dsn = _normalize_asyncpg_dsn(self._dsn)
            try:
                bootstrap_conn = await asyncpg.connect(
                    dsn=normalized_dsn,
                    timeout=3.0,
                )
                try:
                    await bootstrap_conn.execute(DDL_CREATE_EXTENSION)
                finally:
                    await bootstrap_conn.close()
                self._pool = await asyncpg.create_pool(
                    dsn=normalized_dsn,
                    min_size=1,
                    max_size=5,
                    timeout=3.0,
                    command_timeout=5.0,
                    init=register_vector,
                )
                self._owns_pool = True
            except (OSError, TimeoutError, ValueError, asyncpg.PostgresError) as exc:
                logger.warning("semantic_cache_pg_unavailable", error=str(exc))
                self._use_memory = True
                return

        if self._pool is None:
            self._use_memory = True
            return

        try:
            async with self._pool.acquire() as conn:
                await conn.execute(DDL_CREATE_EXTENSION)
                await conn.execute(DDL_CREATE_TABLE)
                await conn.execute(DDL_CREATE_HNSW_INDEX)
                await conn.execute(DDL_CREATE_TENANT_INDEX)
            self._use_memory = False
        except (OSError, TimeoutError, ValueError, asyncpg.PostgresError) as exc:
            logger.warning("semantic_cache_schema_init_failed", error=str(exc))
            if self._owns_pool and self._pool is not None:
                await self._pool.close()
                self._pool = None
            self._use_memory = True

    async def lookup(
        self,
        tenant_id: str,
        model_name: str,
        prompt_text: str,
    ) -> CacheEntry | None:
        embedding = await self._embedder.embed(prompt_text)

        if self._pool is not None and not self._use_memory:
            try:
                async with self._pool.acquire() as conn:
                    row = await conn.fetchrow(
                        SQL_LOOKUP,
                        Vector(embedding),
                        tenant_id,
                        model_name,
                        self._similarity_threshold,
                    )
                if row is None:
                    return None
                raw_payload = row["response_payload"]
                payload = (
                    json.loads(raw_payload)
                    if isinstance(raw_payload, str)
                    else dict(raw_payload)
                )
                return CacheEntry(
                    tenant_id=str(row["tenant_id"]),
                    model_name=str(row["model_name"]),
                    prompt_hash=str(row["prompt_hash"]),
                    response_payload=payload,
                    token_count_saved=int(row["token_count_saved"]),
                    similarity=float(row["similarity"]),
                )
            except (OSError, TimeoutError, asyncpg.PostgresError) as exc:
                logger.warning("semantic_cache_lookup_fallback", error=str(exc))

        best_row: _MemoryCacheRow | None = None
        best_similarity = -1.0
        async with self._memory_lock:
            for row in self._memory_rows:
                if row.tenant_id != tenant_id or row.model_name != model_name:
                    continue
                score = cosine_similarity(embedding, row.embedding)
                if score >= self._similarity_threshold and score > best_similarity:
                    best_similarity = score
                    best_row = row

        if best_row is None:
            return None
        return CacheEntry(
            tenant_id=best_row.tenant_id,
            model_name=best_row.model_name,
            prompt_hash=best_row.prompt_hash,
            response_payload=dict(best_row.response_payload),
            token_count_saved=best_row.token_count_saved,
            similarity=best_similarity,
        )

    async def store(
        self,
        tenant_id: str,
        model_name: str,
        prompt_text: str,
        response_payload: dict[str, Any],
        token_count_saved: int,
    ) -> None:
        embedding = await self._embedder.embed(prompt_text)
        prompt_hash = compute_prompt_hash(prompt_text)

        if self._pool is not None and not self._use_memory:
            try:
                payload_json = json.dumps(response_payload, separators=(",", ":"))
                async with self._pool.acquire() as conn:
                    await conn.execute(
                        SQL_INSERT,
                        tenant_id,
                        model_name,
                        prompt_hash,
                        Vector(embedding),
                        payload_json,
                        token_count_saved,
                    )
                return
            except (OSError, TimeoutError, asyncpg.PostgresError) as exc:
                logger.warning("semantic_cache_store_fallback", error=str(exc))

        async with self._memory_lock:
            self._memory_rows.append(
                _MemoryCacheRow(
                    tenant_id=tenant_id,
                    model_name=model_name,
                    prompt_hash=prompt_hash,
                    embedding=embedding,
                    response_payload=dict(response_payload),
                    token_count_saved=token_count_saved,
                )
            )

    async def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            await self._pool.close()
            self._pool = None
