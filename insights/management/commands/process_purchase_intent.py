"""Turn persisted sentiment rows into purchase intent and affiliate recommendations."""

from __future__ import annotations

import json
from decimal import Decimal

from django.core.management.base import BaseCommand, CommandError
from insights.models import AffiliateProduct, AffiliateRecommendation, PurchaseIntentAssessment
from insights.services.content_rag_pipeline import refresh_content_rag
from insights.services.pipeline_repository import fetch_sentiment_rows, latest_completed_run_id
from insights.services.purchase_intent import SCORER_VERSION, analyse_purchase_intent
from insights.services.recommendations import rank_products


class Command(BaseCommand):
    help = "Tạo purchase intent, RAG catalog retrieval và affiliate recommendation từ một NLP run."

    def add_arguments(self, parser):
        parser.add_argument("--run-id", default="", help="Mặc định dùng NLP run COMPLETED mới nhất.")
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--top-k", type=int, default=3)
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument(
            "--skip-rag-persist",
            action="store_true",
            help="Tính RAG từ run mới nhưng không ghi lại profile/retrieval vào DB.",
        )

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

        intent_results = {
            source.comment_id: analyse_purchase_intent(
                source.text,
                final_sentiment=source.final_sentiment,
                sarcasm=source.sarcasm,
                mixed_sentiment=source.mixed_sentiment,
            )
            for source in rows
        }
        purchase_intent_texts = {
            source.comment_id: source.text
            for source in rows
            if intent_results[source.comment_id].label != "NO_INTENT"
        }
        rag_matches, rag_report = refresh_content_rag(
            rows=rows,
            products=products,
            top_k=max(1, options["top_k"]),
            persist=not options["dry_run"] and not options["skip_rag_persist"],
            purchase_intent_by_comment=purchase_intent_texts,
        )
        counters = {
            "processed": 0,
            "ready_to_buy": 0,
            "recommendations": 0,
            "review_required": 0,
            "rag_used_for_affiliate": 0,
            **rag_report.as_dict(),
        }
        pending_assessments = []
        pending_recommendations = []
        batch_size = 5000

        def flush_batch() -> None:
            if not pending_assessments:
                return
            created = PurchaseIntentAssessment.objects.bulk_create(
                pending_assessments,
                batch_size=batch_size,
            )
            by_comment_id = {item.comment_id: item for item in created}
            AffiliateRecommendation.objects.bulk_create(
                [
                    AffiliateRecommendation(
                        assessment=by_comment_id[comment_id],
                        product=product,
                        rank=rank,
                        relevance_score=Decimal(str(relevance_score)),
                        rationale=evidence,
                    )
                    for comment_id, product, rank, relevance_score, evidence
                    in pending_recommendations
                ],
                batch_size=batch_size,
            )
            pending_assessments.clear()
            pending_recommendations.clear()

        for source in rows:
            result = intent_results[source.comment_id]
            counters["processed"] += 1
            counters["ready_to_buy"] += int(result.label == "READY_TO_BUY")
            counters["review_required"] += int(result.requires_review)
            recommendations: list[tuple[object, float, dict[str, object]]] = []
            # Any classified intent is a useful audience query for RAG. The
            # stricter affiliate_eligible flag remains stored for conversion
            # decisions, but it must not hide researching/considering users
            # from product relevance retrieval.
            if result.label != "NO_INTENT":
                rag_retrievals = rag_matches.get((source.source_type, source.video_id), [])
                if rag_retrievals:
                    recommendations = [
                        (
                            item.product,
                            item.relevance_score,
                            {**item.evidence(), "source": "content_rag"},
                        )
                        for item in rag_retrievals
                    ]
                    counters["rag_used_for_affiliate"] += len(recommendations)
                elif not options["skip_rag_persist"]:
                    # A legacy/fresh database may not yet contain the raw
                    # content document.  Preserve the former transparent
                    # comment/title matcher rather than silently returning no
                    # recommendation, and mark its provenance explicitly.
                    recommendations = [
                        (
                            item.product,
                            item.relevance_score,
                            {
                                "matched_terms": list(item.matched_terms),
                                "source": "comment_content_fallback",
                            },
                        )
                        for item in rank_products(
                            text=source.text,
                            content_title=" ".join((
                                source.content_title,
                                source.content_description,
                            )),
                            content_category=source.content_category,
                            intent_score=result.score,
                            products=products,
                            limit=max(1, options["top_k"]),
                        )
                    ]
                counters["recommendations"] += len(recommendations)

            if options["dry_run"]:
                continue
            pending_assessments.append(PurchaseIntentAssessment(
                run_id=source.run_id,
                comment_id=source.comment_id,
                video_id=source.video_id,
                channel_id=source.channel_id,
                comment_text=source.text,
                content_title=source.content_title[:500],
                content_category=source.content_category[:120],
                final_sentiment=source.final_sentiment[:3],
                intent_label=result.label,
                intent_score=result.score,
                confidence=Decimal(str(result.confidence)),
                affiliate_eligible=result.affiliate_eligible,
                requires_review=result.requires_review,
                evidence={"reasons": list(result.reasons)},
                scorer_version=SCORER_VERSION,
            ))
            pending_recommendations.extend(
                (source.comment_id, product, index, relevance_score, evidence)
                for index, (product, relevance_score, evidence)
                in enumerate(recommendations, start=1)
            )
            if len(pending_assessments) >= batch_size:
                flush_batch()

        if not options["dry_run"]:
            flush_batch()

        self.stdout.write(json.dumps({"run_id": run_id, **counters}, ensure_ascii=False))
