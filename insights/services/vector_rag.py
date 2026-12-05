"""Optional pgvector persistence and semantic retrieval for the two RAG corpora.

The web dashboard remains usable without the optional embedding runtime.  The
GPU/worker environment can build the indexes with ``build_vector_rag`` after
the ``vector`` extension is enabled in PostgreSQL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from django.db import connection


EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSION = 384
NAMESPACE_CONTENT = "content_product"
NAMESPACE_INTENT = "purchase_intent"


@dataclass(frozen=True)
class VectorRecord:
    namespace: str
    source_key: str
    text: str
    metadata: dict[str, object]


def _vector_literal(values: Iterable[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"


def _provider(model_name: str = EMBEDDING_MODEL):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - exercised in worker setup
        raise RuntimeError(
            "Thiếu sentence-transformers. Cài requirements.txt ở worker NLP "
            "trước khi build vector RAG."
        ) from exc
    return SentenceTransformer(model_name)


def _ensure_postgres() -> None:
    if connection.vendor != "postgresql":
        raise RuntimeError("pgvector RAG yêu cầu PostgreSQL; môi trường hiện tại không phải PostgreSQL.")


def upsert_records(
    records: Iterable[VectorRecord],
    *,
    model_name: str = EMBEDDING_MODEL,
    batch_size: int = 128,
) -> int:
    """Embed and upsert records into the pgvector table."""
    _ensure_postgres()
    records = [record for record in records if record.text.strip()]
    if not records:
        return 0
    model = _provider(model_name)
    count = 0
    with connection.cursor() as cursor:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            embeddings = model.encode(
                [record.text for record in batch],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for record, embedding in zip(batch, embeddings):
                cursor.execute(
                    """
                    INSERT INTO insights_rag_embedding
                        (namespace, source_key, text_content, metadata, embedding, updated_at)
                    VALUES (%s, %s, %s, %s::jsonb, %s::vector, NOW())
                    ON CONFLICT (namespace, source_key) DO UPDATE SET
                        text_content = EXCLUDED.text_content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW()
                    """,
                    [
                        record.namespace,
                        record.source_key,
                        record.text,
                        _json(record.metadata),
                        _vector_literal(embedding),
                    ],
                )
                count += 1
    return count


def search_records(
    namespace: str,
    query: str,
    *,
    limit: int = 5,
    model_name: str = EMBEDDING_MODEL,
) -> list[dict[str, object]]:
    """Return nearest records with cosine similarity and persisted metadata."""
    _ensure_postgres()
    if not query.strip():
        return []
    embedding = _provider(model_name).encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    )[0]
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT source_key, text_content, metadata,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM insights_rag_embedding
            WHERE namespace = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            [_vector_literal(embedding), namespace, _vector_literal(embedding), limit],
        )
        columns = [column[0] for column in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _json(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, default=str)
