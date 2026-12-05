"""Persistence boundary for retrieval-grounded content recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable

from django.db import transaction

from insights.models import AffiliateProduct, ContentRagProfile, ContentRagRecommendation
from insights.services.content_rag import (
    CONTENT_RAG_VERSION,
    ContentDocument,
    RagRetrieval,
    build_channel_profile,
    build_profile,
    retrieve_catalog_products,
)
from insights.services.recommendations import tokenize


@dataclass(frozen=True)
class RagRefreshReport:
    profiles: int
    retrievals: int
    skipped: int

    def as_dict(self) -> dict[str, int]:
        return {
            "rag_profiles": self.profiles,
            "rag_retrievals": self.retrievals,
            "rag_skipped": self.skipped,
        }


def _source_key(source_type: str, content_id: str) -> tuple[str, str]:
    return source_type, content_id


def documents_from_sentiment_rows(
    rows: Iterable[object],
    *,
    purchase_intent_by_comment: dict[str, str] | None = None,
) -> list[ContentDocument]:
    """Deduplicate comment rows into one RAG document per content item."""
    purchase_intent_by_comment = purchase_intent_by_comment or {}
    documents: dict[tuple[str, str], ContentDocument] = {}
    for row in rows:
        source_type = str(getattr(row, "source_type", "") or "")
        content_id = str(getattr(row, "video_id", "") or "")
        if source_type not in {"video", "short"} or not content_id:
            continue
        key = _source_key(source_type, content_id)
        document = documents.get(key)
        intent_text = purchase_intent_by_comment.get(str(getattr(row, "comment_id", "") or ""))
        if document is None:
            documents[key] = ContentDocument(
                content_id=content_id,
                source_type=source_type,
                channel_id=str(getattr(row, "channel_id", "") or ""),
                title=str(getattr(row, "content_title", "") or ""),
                category=str(getattr(row, "content_category", "") or ""),
                description=str(getattr(row, "content_description", "") or ""),
                channel_name=str(getattr(row, "channel_name", "") or ""),
                audience_intent_texts=(str(getattr(row, "text", "") or ""),) if intent_text else (),
            )
        elif intent_text:
            documents[key] = ContentDocument(
                content_id=document.content_id,
                source_type=document.source_type,
                channel_id=document.channel_id,
                title=document.title,
                category=document.category,
                description=document.description,
                transcript=document.transcript,
                channel_name=document.channel_name,
                audience_intent_texts=(*document.audience_intent_texts, str(getattr(row, "text", "") or "")),
            )
    return list(documents.values())


def refresh_content_rag(
    *,
    rows: Iterable[object],
    products: Iterable[AffiliateProduct],
    top_k: int = 5,
    persist: bool = True,
    purchase_intent_by_comment: dict[str, str] | None = None,
) -> tuple[dict[tuple[str, str], list[RagRetrieval]], RagRefreshReport]:
    """Build profiles and retrieve only products grounded in catalog overlap."""
    rows = list(rows)
    products = list(products)
    documents = documents_from_sentiment_rows(
        rows,
        purchase_intent_by_comment=purchase_intent_by_comment,
    )
    product_terms_cache = {
        product.id: tokenize(" ".join((
            product.name,
            product.category,
            product.description,
            product.keywords,
        )))
        for product in products
    }
    channel_profiles = {
        channel_id: build_channel_profile([doc for doc in documents if doc.channel_id == channel_id])
        for channel_id in {doc.channel_id for doc in documents if doc.channel_id}
    }
    if purchase_intent_by_comment is None:
        retrieval_documents = documents
    else:
        intent_content_keys = {
            _source_key(str(getattr(row, "source_type", "") or ""), str(getattr(row, "video_id", "") or ""))
            for row in rows
            if str(getattr(row, "comment_id", "") or "") in purchase_intent_by_comment
        }
        retrieval_documents = [
            document for document in documents
            if _source_key(document.source_type, document.content_id) in intent_content_keys
        ]
    matches_by_content: dict[tuple[str, str], list[RagRetrieval]] = {}
    profile_count = 0
    retrieval_count = 0
    skipped = 0

    existing_profiles = {
        _source_key(profile.source_type, profile.content_id): profile
        for profile in ContentRagProfile.objects.filter(
            source_type__in={document.source_type for document in retrieval_documents},
            content_id__in={document.content_id for document in retrieval_documents},
        ).prefetch_related("retrievals__product")
    } if persist else {}

    for document in retrieval_documents:
        profile_payload = build_profile(document)
        channel_profile = channel_profiles.get(document.channel_id, {})
        key = _source_key(document.source_type, document.content_id)
        existing = existing_profiles.get(key)
        if (
            persist
            and existing is not None
            and existing.source_fingerprint == document.fingerprint()
            and existing.retrieval_version == CONTENT_RAG_VERSION
            and (existing.profile or {}).get("channel_profile", {}) == channel_profile
        ):
            matches = [
                RagRetrieval(
                    product=item.product,
                    relevance_score=float(item.relevance_score),
                    matched_terms=tuple((item.evidence or {}).get("matched_terms", ())),
                    matched_fields=tuple((item.evidence or {}).get("matched_fields", ())),
                )
                for item in existing.retrievals.all()
            ]
            matches_by_content[key] = matches
            profile_count += 1
            retrieval_count += len(matches)
            continue
        matches = retrieve_catalog_products(
            document,
            products,
            limit=top_k,
            channel_profile=channel_profile,
            product_terms_cache=product_terms_cache,
        )
        matches_by_content[key] = matches
        if not persist:
            profile_count += 1
            retrieval_count += len(matches)
            continue

        with transaction.atomic():
            profile, _ = ContentRagProfile.objects.update_or_create(
                source_type=document.source_type,
                content_id=document.content_id,
                defaults={
                    "channel_id": document.channel_id,
                    "content_title": document.title[:500],
                    "content_category": document.category[:120],
                    "content_description": document.description,
                    # No transcript API is wired yet.  The explicit empty field
                    # keeps this source auditable instead of pretending it exists.
                    "transcript_text": document.transcript,
                    "source_fingerprint": document.fingerprint(),
                    "profile": {**profile_payload, "channel_profile": channel_profile},
                    "retrieval_version": CONTENT_RAG_VERSION,
                },
            )
            profile.retrievals.all().delete()
            ContentRagRecommendation.objects.bulk_create([
                ContentRagRecommendation(
                    profile=profile,
                    product=match.product,
                    rank=rank,
                    relevance_score=Decimal(str(match.relevance_score)),
                    evidence=match.evidence(),
                )
                for rank, match in enumerate(matches, start=1)
            ])
        profile_count += 1
        retrieval_count += len(matches)

    skipped = max(0, len(rows) - len(documents)) + max(0, len(documents) - len(retrieval_documents))
    return matches_by_content, RagRefreshReport(
        profiles=profile_count,
        retrievals=retrieval_count,
        skipped=skipped,
    )
