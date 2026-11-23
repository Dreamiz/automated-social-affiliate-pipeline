"""Turn persisted sentiment rows into purchase intent and affiliate recommendations."""

from __future__ import annotations

import json
from decimal import Decimal

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from insights.models import AffiliateProduct, AffiliateRecommendation, PurchaseIntentAssessment
from insights.services.pipeline_repository import fetch_sentiment_rows, latest_completed_run_id
from insights.services.purchase_intent import SCORER_VERSION, analyse_purchase_intent
from insights.services.recommendations import rank_products


class Command(BaseCommand):
    help = "Tạo purchase intent và content-based affiliate recommendation từ một NLP run."

    def add_arguments(self, parser):
        parser.add_argument("--run-id", default="", help="Mặc định dùng NLP run COMPLETED mới nhất.")
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--top-k", type=int, default=3)
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        run_id = options["run_id"] or latest_completed_run_id()
        if not run_id:
            raise CommandError("Chưa có NLP run COMPLETED để tính purchase intent.")
        rows = fetch_sentiment_rows(run_id, limit=options["limit"])
        products = list(AffiliateProduct.objects.filter(is_active=True))
        if not products:
            self.stdout.write(self.style.WARNING(
                "Catalog đang trống. Intent vẫn được lưu, nhưng chưa có recommendation."
            ))

        counters = {"processed": 0, "ready_to_buy": 0, "recommendations": 0, "review_required": 0}
        for source in rows:
            result = analyse_purchase_intent(
                source.text,
                final_sentiment=source.final_sentiment,
                sarcasm=source.sarcasm,
                mixed_sentiment=source.mixed_sentiment,
            )
            counters["processed"] += 1
            counters["ready_to_buy"] += int(result.label == "READY_TO_BUY")
            counters["review_required"] += int(result.requires_review)
            recommendations = []
            if result.affiliate_eligible:
                recommendations = rank_products(
                    text=source.text,
                    content_title=source.content_title,
                    content_category=source.content_category,
                    intent_score=result.score,
                    products=products,
                    limit=max(1, options["top_k"]),
                )
                counters["recommendations"] += len(recommendations)

            if options["dry_run"]:
                continue
            with transaction.atomic():
                assessment, _ = PurchaseIntentAssessment.objects.update_or_create(
                    run_id=source.run_id,
                    comment_id=source.comment_id,
                    defaults={
                        "video_id": source.video_id,
                        "channel_id": source.channel_id,
                        "comment_text": source.text,
                        "content_title": source.content_title[:500],
                        "content_category": source.content_category[:120],
                        "final_sentiment": source.final_sentiment[:3],
                        "intent_label": result.label,
                        "intent_score": result.score,
                        "confidence": Decimal(str(result.confidence)),
                        "affiliate_eligible": result.affiliate_eligible,
                        "requires_review": result.requires_review,
                        "evidence": {"reasons": list(result.reasons)},
                        "scorer_version": SCORER_VERSION,
                    },
                )
                assessment.recommendations.all().delete()
                AffiliateRecommendation.objects.bulk_create([
                    AffiliateRecommendation(
                        assessment=assessment,
                        product=item.product,
                        rank=index,
                        relevance_score=Decimal(str(item.relevance_score)),
                        rationale={"matched_terms": list(item.matched_terms)},
                    )
                    for index, item in enumerate(recommendations, start=1)
                ])

        self.stdout.write(json.dumps({"run_id": run_id, **counters}, ensure_ascii=False))
