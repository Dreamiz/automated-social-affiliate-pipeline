"""Rebuild the persisted content-to-catalog retrieval evidence for one NLP run."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from insights.models import AffiliateProduct
from insights.services.content_rag_pipeline import refresh_content_rag
from insights.services.pipeline_repository import fetch_sentiment_rows, latest_completed_run_id


class Command(BaseCommand):
    help = "Tạo Content Profile và RAG retrieval từ Video/Short sang Affiliate Catalog."

    def add_arguments(self, parser):
        parser.add_argument("--run-id", default="", help="Mặc định dùng NLP run COMPLETED mới nhất.")
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--top-k", type=int, default=5)
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        run_id = options["run_id"] or latest_completed_run_id()
        if not run_id:
            raise CommandError("Chưa có NLP run COMPLETED để xây Content RAG.")
        rows = fetch_sentiment_rows(run_id, limit=options["limit"])
        products = list(AffiliateProduct.objects.filter(is_active=True))
        _, report = refresh_content_rag(
            rows=rows,
            products=products,
            top_k=max(1, options["top_k"]),
            persist=not options["dry_run"],
        )
        self.stdout.write(json.dumps(
            {"run_id": run_id, "dry_run": options["dry_run"], **report.as_dict()},
            ensure_ascii=False,
        ))
