from __future__ import annotations

from django.db import DatabaseError, connection
from django.db.models import Count
from django.http import JsonResponse
from django.shortcuts import render

from .models import AffiliateProduct, PurchaseIntentAssessment
from .services.pipeline_repository import latest_run_overview


def _intent_metrics(queryset):
    grouped = queryset.values("intent_label").annotate(total=Count("id"))
    values = {item["intent_label"]: item["total"] for item in grouped}
    return {
        "ready_to_buy": values.get("READY_TO_BUY", 0),
        "considering": values.get("CONSIDERING", 0),
        "researching": values.get("RESEARCHING", 0),
        "no_intent": values.get("NO_INTENT", 0),
    }


def dashboard(request):
    overview = latest_run_overview() or {
        "run_id": "Chưa có NLP run",
        "total_comments": 0,
        "pos_count": 0,
        "neg_count": 0,
        "neu_count": 0,
        "sarcasm_count": 0,
        "mixed_count": 0,
        "review_count": 0,
    }
    selected_run = request.GET.get("run_id") or overview["run_id"]
    assessments = PurchaseIntentAssessment.objects.all()
    if selected_run != "Chưa có NLP run":
        assessments = assessments.filter(run_id=selected_run)
    intent_metrics = _intent_metrics(assessments)
    high_intent = list(
        assessments.filter(intent_label__in=("READY_TO_BUY", "CONSIDERING"))
        .prefetch_related("recommendations__product")
        .order_by("-intent_score", "-updated_at")[:20]
    )
    for assessment in high_intent:
        assessment.top_recommendation = next(iter(assessment.recommendations.all()), None)

    return render(request, "insights/dashboard.html", {
        "overview": overview,
        "intent_metrics": intent_metrics,
        "high_intent": high_intent,
        "catalog_count": AffiliateProduct.objects.filter(is_active=True).count(),
        "assessment_count": assessments.count(),
    })


def catalog(request):
    products = AffiliateProduct.objects.all()
    category = request.GET.get("category", "")
    if category:
        products = products.filter(category=category)
    categories = AffiliateProduct.objects.order_by("category").values_list("category", flat=True).distinct()
    return render(request, "insights/catalog.html", {
        "products": products,
        "categories": categories,
        "selected_category": category,
    })


def summary_api(request):
    overview = latest_run_overview() or {}
    assessments = PurchaseIntentAssessment.objects.all()
    if overview.get("run_id"):
        assessments = assessments.filter(run_id=overview["run_id"])
    return JsonResponse({
        "nlp": overview,
        "intent": _intent_metrics(assessments),
        "affiliate": {
            "active_products": AffiliateProduct.objects.filter(is_active=True).count(),
            "eligible_comments": assessments.filter(affiliate_eligible=True).count(),
            "review_required": assessments.filter(requires_review=True).count(),
        },
    })


def health(request):
    try:
        connection.ensure_connection()
        database = "connected"
    except DatabaseError:
        database = "unavailable"
    status = 200 if database == "connected" else 503
    return JsonResponse({"status": "ok" if status == 200 else "degraded", "database": database}, status=status)
