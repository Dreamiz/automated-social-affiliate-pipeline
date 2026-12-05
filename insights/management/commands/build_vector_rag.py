"""Build pgvector indexes for content/product RAG and purchase-intent examples."""

from collections import OrderedDict
from types import SimpleNamespace

from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from insights.models import AffiliateProduct, PurchaseIntentAssessment
from insights.services.pipeline_repository import latest_completed_run_id
from insights.services.vector_rag import (
    EMBEDDING_MODEL,
    NAMESPACE_CONTENT,
    NAMESPACE_INTENT,
    VectorRecord,
    upsert_records,
)


class Command(BaseCommand):
    help = "Build pgvector indexes for content/product RAG and purchase-intent examples."

    def add_arguments(self, parser):
        parser.add_argument("--run-id", default="", help="NLP run; mặc định là run COMPLETED mới nhất.")
        parser.add_argument("--namespace", choices=("all", "content", "intent"), default="all")
        parser.add_argument("--model", default=EMBEDDING_MODEL)
        parser.add_argument("--batch-size", type=int, default=512)
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        run_id = options["run_id"] or latest_completed_run_id()
        if not run_id:
            raise CommandError("Chưa có NLP run COMPLETED để xây vector RAG.")
        namespace = options["namespace"]
        content_records = self._content_records(run_id) if namespace in {"all", "content"} else []
        intent_records = self._intent_records(run_id) if namespace in {"all", "intent"} else []
        products = list(AffiliateProduct.objects.filter(is_active=True)) if namespace in {"all", "content"} else []
        product_records = [
            VectorRecord(
                namespace=NAMESPACE_CONTENT,
                source_key=f"product:{product.id}",
                text=" ".join((product.name, product.category, product.description, product.keywords)),
                metadata={"kind": "product", "product_id": product.id, "category": product.category},
            )
            for product in products
        ]
        records = content_records + product_records + intent_records
        if options["dry_run"]:
            self.stdout.write(self.style.WARNING(f"DRY RUN: {len(records)} vector records for {run_id}"))
            return
        try:
            written = upsert_records(
                records,
                model_name=options["model"],
                batch_size=max(1, options["batch_size"]),
            )
        except RuntimeError as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(
            f"Vector RAG hoàn tất: {written} records; content={len(content_records)}, "
            f"products={len(product_records)}, purchase_intent={len(intent_records)}; run={run_id}"
        ))

    @staticmethod
    def _content_records(run_id):
        # Only one representative row per content is needed for the content
        # namespace. Avoid loading every comment of a large NLP run just to
        # discover the same video/short metadata repeatedly.
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT DISTINCT ON (result.video_id, comment.source_type)
                    COALESCE(result.video_id, '') AS video_id,
                    COALESCE(result.channel_id, '') AS channel_id,
                    COALESCE(channel.name, '') AS channel_name,
                    comment.source_type,
                    COALESCE(NULLIF(result.result_payload ->> 'video_title', ''), video.title, short.title, '') AS content_title,
                    COALESCE(NULLIF(result.result_payload ->> 'category', ''), video.category, short.category, '') AS content_category,
                    COALESCE(video.description, short.description, '') AS content_description
                FROM sentiment_comment_results AS result
                INNER JOIN youtube_comments AS comment ON comment.comment_id = result.comment_id
                LEFT JOIN youtube_channels AS channel ON channel.channel_id = result.channel_id
                LEFT JOIN videos AS video ON comment.source_type = 'video' AND video.video_id = result.video_id
                LEFT JOIN youtube_shorts AS short ON comment.source_type = 'short' AND short.video_id = result.video_id
                WHERE result.run_id = %s
                ORDER BY result.video_id, comment.source_type, result.comment_id
                """,
                [run_id],
            )
            columns = [column[0] for column in cursor.description]
            rows = [SimpleNamespace(**dict(zip(columns, row))) for row in cursor.fetchall()]
        grouped = OrderedDict()
        for row in rows:
            key = f"{row.source_type}:{row.video_id}"
            grouped.setdefault(key, row)
        return [
            VectorRecord(
                namespace=NAMESPACE_CONTENT,
                source_key=f"content:{key}",
                text=" ".join((
                    row.content_title,
                    row.content_category,
                    row.content_description,
                    row.channel_name,
                )),
                metadata={
                    "kind": "content",
                    "source_type": row.source_type,
                    "content_id": row.video_id,
                    "channel_id": row.channel_id,
                },
            )
            for key, row in grouped.items()
        ]

    @staticmethod
    def _intent_records(run_id):
        return [
            VectorRecord(
                namespace=NAMESPACE_INTENT,
                source_key=f"assessment:{assessment.id}",
                text=" ".join((assessment.comment_text, assessment.content_title, assessment.content_category)),
                metadata={
                    "kind": "purchase_intent_example",
                    "assessment_id": assessment.id,
                    "intent_label": assessment.intent_label,
                    "intent_score": assessment.intent_score,
                    "requires_review": assessment.requires_review,
                },
            )
            for assessment in PurchaseIntentAssessment.objects.filter(run_id=run_id).exclude(
                intent_label=PurchaseIntentAssessment.IntentLabel.NO_INTENT
            )
        ]
