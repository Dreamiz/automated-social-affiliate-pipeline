from __future__ import annotations

from math import ceil
from collections import Counter
from typing import Any
from urllib.parse import urlencode

from django.db import DatabaseError, connection
from django.db.models import Count, Q
from django.core.paginator import Paginator
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.urls import reverse

from .access import dashboard_access_required
from .models import (
    AffiliateProduct,
    AffiliateRecommendation,
    ContentRagProfile,
    ContentRagRecommendation,
    PurchaseIntentAssessment,
)
from .services.pipeline_repository import (
    fetch_channel_status_inputs,
    fetch_channel,
    fetch_channel_page,
    fetch_channel_suggestions,
    fetch_channel_titles,
    fetch_content_activity,
    fetch_content_comments,
    fetch_comment_contexts,
    fetch_content_detail,
    fetch_content_page,
    fetch_content_sentiment,
    fetch_corpus_scope,
    fetch_matching_channel_ids,
    latest_completed_run_id,
    latest_run_overview,
)
from .services.content_rag import CONTENT_RAG_VERSION
from .services.channel_status import classify_channels
from .services.recommendations import rank_products


DEFAULT_COUNTRY = "VN"
CONTENT_PAGE_SIZE = 50
DEFAULT_CHANNEL_FILTERS = ("video", "short")
CHANNEL_FILTER_OPTIONS = frozenset(("all", "video", "short", "empty", "comments"))
CONTENT_SORT_OPTIONS = frozenset(("newest", "views_desc", "views_asc", "comments_desc", "comments_asc"))
COMMENT_SORT_OPTIONS = frozenset(("newest", "likes_desc"))
DISPLAY_LIMIT_OPTIONS = frozenset(("all", "5", "10", "20"))
COMMENT_LABEL_OPTIONS = frozenset(("all", "POS", "NEU", "NEG"))
COMMENT_FLAG_OPTIONS = frozenset(("all", "sarcasm", "mixed"))
COMMENT_INTENT_OPTIONS = frozenset(("all", "purchase", "no_intent"))


def _intent_metrics(queryset):
    grouped = queryset.values("intent_label").annotate(total=Count("id"))
    values = {item["intent_label"]: item["total"] for item in grouped}
    return {
        "ready_to_buy": values.get("READY_TO_BUY", 0),
        "considering": values.get("CONSIDERING", 0),
        "researching": values.get("RESEARCHING", 0),
        "no_intent": values.get("NO_INTENT", 0),
    }


def _assessment_dashboard_data(
    run_id: str | None,
    channel_ids: list[str] | None = None,
    intent_label: str | None = None,
) -> tuple[dict[str, int], list[PurchaseIntentAssessment], int]:
    """Read optional post-NLP records, optionally constrained to searched Channels."""
    try:
        assessments = PurchaseIntentAssessment.objects.all()
        if run_id:
            assessments = assessments.filter(run_id=run_id)
        if channel_ids is not None:
            assessments = assessments.filter(channel_id__in=channel_ids)
        metrics = _intent_metrics(assessments)
        high_intent = (
            assessments.filter(intent_label=intent_label) if intent_label else assessments.filter(intent_label__in=("READY_TO_BUY", "CONSIDERING"))
        )
        high_intent = list(
            high_intent
            .prefetch_related("recommendations__product")
            .order_by("-intent_score", "-updated_at")[:12]
        )
        for assessment in high_intent:
            assessment.top_recommendation = next(iter(assessment.recommendations.all()), None)
        return metrics, high_intent, assessments.count()
    except DatabaseError:
        return _intent_metrics(PurchaseIntentAssessment.objects.none()), [], 0


def _active_catalog_count() -> int:
    try:
        return AffiliateProduct.objects.filter(is_active=True).count()
    except DatabaseError:
        return 0


def _active_catalog_breakdown() -> tuple[int | None, list[dict[str, Any]]]:
    """Group exactly the active products using the catalog's marketplace classifier."""
    try:
        products = AffiliateProduct.objects.filter(is_active=True).only(
            "merchant", "product_url", "affiliate_url", "source_payload"
        ).iterator(chunk_size=1000)
        counts = Counter(product.marketplace_label for product in products)
    except DatabaseError:
        return None, []
    total = sum(counts.values())
    rows = [{"label": label if label != "Khác" else "Khác / chưa xác định",
             "count": count, "percent": round(count * 100 / total, 1)}
            for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    return total, rows


def _channel_status_summary(rows, statuses):
    """Count all VN channels used by the classifier, including unclassified channels."""
    counts = Counter(statuses.get(str(row['channel_id']), 'Chưa phân loại') for row in rows)
    maximum = max(counts.values(), default=0)
    return [{"label": label, "count": counts[label], "width": round(100 * counts[label] / maximum, 1) if maximum else 0}
            for label in ("Viral", "Trend", "Developing", "NotViral", "Chưa phân loại")]


def _enrich_assessment_origins(assessments):
    origins = fetch_comment_contexts([item.comment_id for item in assessments])
    for item in assessments:
        origin = origins.get(item.comment_id, {})
        item.source_type_display = {"video": "Video", "short": "Short"}.get(
            str(origin.get("source_type") or "").lower(), "Chưa xác định loại nội dung"
        )
        item.source_channel_name = origin.get("channel_name") or item.channel_id or "Chưa xác định kênh"
        item.source_content_title = item.content_title or origin.get("content_title") or "Chưa xác định tiêu đề"


def _requested_page(request) -> int:
    try:
        return max(1, int(request.GET.get("page", "1")))
    except (TypeError, ValueError):
        return 1


def _requested_search(request) -> str:
    """Normalize a user-entered explorer query before it reaches repository SQL."""
    return " ".join(str(request.GET.get("q", "")).split())[:100]


def _requested_channel_filters(request) -> tuple[str, ...]:
    """Read the compact filter picker while keeping the content view by default."""
    raw_values = [str(value).lower() for value in request.GET.getlist("has")]
    selected = {value for value in raw_values if value in CHANNEL_FILTER_OPTIONS}
    if "all" in selected:
        return ()
    if not selected:
        selected = set(DEFAULT_CHANNEL_FILTERS)
    return tuple(value for value in ("video", "short", "empty", "comments") if value in selected)


def _requested_choice(request, name: str, allowed: frozenset[str], default: str) -> str:
    value = str(request.GET.get(name, default)).lower()
    return value if value in allowed else default


def _page_size_from_limit(value: str) -> int:
    """`all` keeps complete result navigation without rendering an unbounded table."""
    return 50 if value == "all" else int(value)


def _channel_filter_query(filters: tuple[str, ...]) -> str:
    return urlencode([( "has", value) for value in filters])


def _selected_run(request) -> str | None:
    """Allow a historical run only when explicitly supplied; otherwise use latest."""
    return request.GET.get("run_id") or latest_completed_run_id()


def _format_duration(seconds: int) -> str:
    seconds = max(0, int(seconds or 0))
    minutes, remaining = divmod(seconds, 60)
    if minutes:
        return f"{minutes} phút {remaining:02d} giây"
    return f"{remaining} giây"


def _enrich_channel_intent_metrics(items: list[dict[str, Any]], run_id: str | None) -> None:
    """Attach optional intent metrics without hiding raw channel data on a fresh DB."""
    if not run_id or not items:
        return
    channel_ids = [str(item.get("channel_id") or "") for item in items]
    channel_ids = [channel_id for channel_id in channel_ids if channel_id]
    if not channel_ids:
        return
    try:
        rows = (
            PurchaseIntentAssessment.objects.filter(run_id=run_id, channel_id__in=channel_ids)
            .values("channel_id")
            .annotate(
                intent_signal_count=Count(
                    "id",
                    filter=Q(intent_label__in=("READY_TO_BUY", "CONSIDERING")),
                ),
                affiliate_ready_count=Count("id", filter=Q(affiliate_eligible=True)),
            )
        )
        metrics = {row["channel_id"]: row for row in rows}
    except DatabaseError:
        return
    for item in items:
        values = metrics.get(item.get("channel_id"), {})
        item["intent_signal_count"] = int(values.get("intent_signal_count", 0) or 0)
        item["affiliate_ready_count"] = int(values.get("affiliate_ready_count", 0) or 0)


def _enrich_comment_intent_metrics(comments: list[dict[str, Any]], run_id: str | None) -> None:
    if not run_id or not comments:
        return
    comment_ids = [str(item.get("comment_id") or "") for item in comments]
    comment_ids = [comment_id for comment_id in comment_ids if comment_id]
    if not comment_ids:
        return
    try:
        assessments = PurchaseIntentAssessment.objects.filter(
            run_id=run_id,
            comment_id__in=comment_ids,
        ).only("comment_id", "intent_label", "intent_score", "affiliate_eligible")
        values = {assessment.comment_id: assessment for assessment in assessments}
    except DatabaseError:
        return
    for item in comments:
        assessment = values.get(item.get("comment_id"))
        if assessment is None:
            continue
        item["intent_label"] = assessment.intent_label
        item["intent_score"] = assessment.intent_score
        item["affiliate_eligible"] = assessment.affiliate_eligible
        item["has_purchase_intent"] = assessment.intent_label != "NO_INTENT"


def _recommendations_for_context(
    *,
    run_id: str | None,
    channel_id: str,
    content_id: str = "",
    source_type: str = "",
    content_title: str = "",
    content_category: str = "",
    channel_name: str = "",
) -> list[dict[str, Any]]:
    """Return audited recommendations, then an explicitly marked content fallback."""
    if run_id:
        try:
            recommendations = AffiliateRecommendation.objects.filter(
                assessment__run_id=run_id,
                assessment__channel_id=channel_id,
            ).select_related("product", "assessment")
            if content_id:
                recommendations = recommendations.filter(assessment__video_id=content_id)

            grouped: dict[int, dict[str, Any]] = {}
            for recommendation in recommendations:
                product = recommendation.product
                entry = grouped.setdefault(
                    product.id,
                    {
                        "product": product,
                        "recommendation_count": 0,
                        "relevance_score": recommendation.relevance_score,
                        "matched_terms": set(),
                        "source": "purchase_intent",
                    },
                )
                entry["recommendation_count"] += 1
                entry["relevance_score"] = max(entry["relevance_score"], recommendation.relevance_score)
                rationale = recommendation.rationale if isinstance(recommendation.rationale, dict) else {}
                if rationale.get("source") == "content_rag":
                    entry["source"] = "rag_purchase_intent"
                entry["matched_terms"].update(rationale.get("matched_terms", []))

            if grouped:
                rows = list(grouped.values())
                for row in rows:
                    row["matched_terms"] = sorted(row["matched_terms"])
                return sorted(
                    rows,
                    key=lambda item: (-float(item["relevance_score"]), -item["recommendation_count"]),
                )[:8]
        except DatabaseError:
            # A fresh dashboard can be deployed before its Django tables are ready.
            pass

    # Content RAG remains useful even when no comment has reached
    # READY_TO_BUY.  It answers product relevance, not purchase intent.
    try:
        all_profiles = ContentRagProfile.objects.filter(channel_id=channel_id)
        profiles = all_profiles.filter(
            channel_id=channel_id,
            retrieval_version=CONTENT_RAG_VERSION,
        )
        if content_id:
            all_profiles = all_profiles.filter(content_id=content_id)
            profiles = profiles.filter(content_id=content_id)
            if source_type in {"video", "short"}:
                all_profiles = all_profiles.filter(source_type=source_type)
                profiles = profiles.filter(source_type=source_type)
        retrievals = (
            ContentRagRecommendation.objects.filter(profile__in=profiles)
            .select_related("profile", "product")
            .order_by("rank", "-relevance_score")
        )
        grouped_rag: dict[int, dict[str, Any]] = {}
        for retrieval in retrievals:
            evidence = retrieval.evidence if isinstance(retrieval.evidence, dict) else {}
            entry = grouped_rag.setdefault(
                retrieval.product_id,
                {
                    "product": retrieval.product,
                    "recommendation_count": 0,
                    "relevance_score": retrieval.relevance_score,
                    "matched_terms": set(),
                    "source": "content_rag",
                },
            )
            entry["relevance_score"] = max(entry["relevance_score"], retrieval.relevance_score)
            entry["matched_terms"].update(evidence.get("matched_terms", []))
        if grouped_rag:
            rows = list(grouped_rag.values())
            for row in rows:
                row["matched_terms"] = sorted(row["matched_terms"])
            return sorted(rows, key=lambda item: -float(item["relevance_score"]))[:8]
        # Do not fall back to the old lexical matcher after a channel profile
        # has been built: an empty gated result is safer than unrelated links.
        if profiles.exists():
            return []
        if all_profiles.exists():
            # A stale profile exists but has not been rebuilt with the current
            # channel-topic gate. Never expose its legacy lexical matches.
            return []
    except DatabaseError:
        pass

    try:
        products = list(AffiliateProduct.objects.filter(is_active=True))
    except DatabaseError:
        products = []
    if not products:
        return []

    if not content_title:
        titles = fetch_channel_titles(channel_id)
        content_title = " ".join(str(item.get("title") or "") for item in titles)
        if not content_category:
            content_category = " ".join(str(item.get("category") or "") for item in titles[:8])

    ranked = rank_products(
        text="",
        content_title=" ".join(filter(None, (channel_name, content_title))),
        content_category=content_category,
        intent_score=0,
        products=products,
        limit=5,
    )
    return [
        {
            "product": item.product,
            "recommendation_count": 0,
            "relevance_score": item.relevance_score,
            "matched_terms": list(item.matched_terms),
            "source": "content_match",
        }
        for item in ranked
    ]


@dashboard_access_required
def dashboard(request):
    """Dashboard landing page: operational scope first, then channel drill-down."""
    overview = latest_run_overview()
    run_id = request.GET.get("run_id") or (overview or {}).get("run_id")
    search_query = _requested_search(request)
    channel_filters = _requested_channel_filters(request)
    channel_filter_query = _channel_filter_query(channel_filters)
    scope = fetch_corpus_scope(DEFAULT_COUNTRY, search=search_query, filters=channel_filters)
    content_count = scope["video_count"] + scope["short_count"]
    scope["content_count"] = content_count
    scope["video_share"] = round((scope["video_count"] / content_count) * 100, 1) if content_count else 0
    scope["short_share"] = round((scope["short_count"] / content_count) * 100, 1) if content_count else 0
    scope.setdefault("video_comment_count", 0)
    scope.setdefault("short_comment_count", 0)
    matching_channel_ids = fetch_matching_channel_ids(
        DEFAULT_COUNTRY,
        search=search_query,
        filters=channel_filters,
    )
    channel_page = fetch_channel_page(
        run_id=run_id,
        country=DEFAULT_COUNTRY,
        search=search_query,
        filters=channel_filters,
        page=_requested_page(request),
        page_size=CONTENT_PAGE_SIZE,
    )
    _enrich_channel_intent_metrics(channel_page["items"], run_id)
    status_inputs = fetch_channel_status_inputs(DEFAULT_COUNTRY)
    status_by_channel = classify_channels(status_inputs)
    for item in channel_page["items"]:
        status = status_by_channel.get(str(item["channel_id"]))
        item["channel_status"] = status or ""
        item["channel_status_css"] = status.lower() if status else ""

    intent_metrics, high_intent, assessment_count = _assessment_dashboard_data(
        run_id,
        matching_channel_ids,
    )
    catalog_count, catalog_breakdown = _active_catalog_breakdown()

    total_pages = max(1, ceil(channel_page["total"] / channel_page["page_size"]))
    return render(request, "insights/dashboard.html", {
        "overview": overview,
        "run_id": run_id or "",
        "scope": scope,
        "channel_page": channel_page,
        "total_pages": total_pages,
        "intent_metrics": intent_metrics,
        "high_intent": high_intent,
        "status_rows": _channel_status_summary(status_inputs, status_by_channel),
        "status_total": len(status_inputs),
        "catalog_count": catalog_count,
        "catalog_breakdown": catalog_breakdown,
        "assessment_count": assessment_count,
        "search_query": search_query,
        "channel_filters": channel_filters,
        "channel_filter_query": channel_filter_query,
    })


@dashboard_access_required
def priority_comments(request):
    run_id = _selected_run(request)
    search_query = _requested_search(request)
    channel_ids = fetch_matching_channel_ids(DEFAULT_COUNTRY, search=search_query, filters=_requested_channel_filters(request))
    labels = dict(PurchaseIntentAssessment.IntentLabel.choices)
    requested_intent = request.GET.get("intent", "")
    selected_intent = requested_intent if requested_intent in labels else ""
    _, high_intent, _ = _assessment_dashboard_data(run_id, channel_ids, selected_intent or None)
    _enrich_assessment_origins(high_intent)
    return render(request, "insights/priority_comments.html", {"high_intent": high_intent, "search_query": search_query, "selected_intent_label": labels.get(selected_intent, "")})


@dashboard_access_required
def channel_suggestions(request):
    """Return compact channel matches for the no-reload explorer typeahead."""
    search_query = _requested_search(request)
    if len(search_query) < 2:
        return JsonResponse({"query": search_query, "suggestions": []})

    suggestions = fetch_channel_suggestions(country=DEFAULT_COUNTRY, search=search_query)
    return JsonResponse({
        "query": search_query,
        "suggestions": [
            {
                "channel_id": item["channel_id"],
                "name": item["name"],
                "thumbnail_url": item["thumbnail_url"],
                "video_count": item["video_count"],
                "short_count": item["short_count"],
                "url": reverse("channel_detail", args=[item["channel_id"]]),
            }
            for item in suggestions
        ],
    })


@dashboard_access_required
def product_suggestions(request):
    """Return compact product matches for the catalog typeahead."""
    query = request.GET.get("q", "").strip()
    if len(query) < 2:
        return JsonResponse({"query": query, "suggestions": []})
    needle = query.casefold()
    products = AffiliateProduct.objects.filter(is_active=True)
    suggestions = []
    for product in products:
        haystack = " ".join((product.name, product.brand, product.category, product.description, product.keywords, product.merchant)).casefold()
        if needle not in haystack:
            continue
        suggestions.append({
            "name": product.name,
            "category": product.category_label,
            "marketplace": product.marketplace_label,
            "price": f"{product.display_price:,.0f}".replace(",", ".") + f" {product.currency}" if product.display_price is not None else "Chưa có giá",
            "thumbnail_url": product.image_url,
            "url": reverse("product_detail", args=[product.id]),
        })
        if len(suggestions) >= 8:
            break
    return JsonResponse({"query": query, "suggestions": suggestions})


@dashboard_access_required
def channel_detail(request, channel_id: str):
    run_id = _selected_run(request)
    channel = fetch_channel(channel_id, run_id)
    if channel is None:
        raise Http404("Không tìm thấy kênh trong corpus đang hiển thị.")
    status = classify_channels(fetch_channel_status_inputs(DEFAULT_COUNTRY)).get(str(channel_id))
    channel["channel_status"] = status or "Chưa phân loại"
    channel["channel_status_css"] = status.lower() if status else "unclassified"
    _enrich_channel_intent_metrics([channel], run_id)
    recommendations = _recommendations_for_context(
        run_id=run_id,
        channel_id=channel_id,
        content_category=channel["category"],
    )
    return render(request, "insights/channel_detail.html", {
        "channel": channel,
        "run_id": run_id or "",
        "recommendations": recommendations,
    })


@dashboard_access_required
def channel_content(request, channel_id: str, source_type: str):
    run_id = _selected_run(request)
    channel = fetch_channel(channel_id, run_id)
    if channel is None:
        raise Http404("Không tìm thấy kênh trong corpus đang hiển thị.")
    _enrich_channel_intent_metrics([channel], run_id)
    search_query = _requested_search(request)
    content_sort = _requested_choice(request, "sort", CONTENT_SORT_OPTIONS, "views_desc")
    content_limit = _requested_choice(request, "limit", DISPLAY_LIMIT_OPTIONS, "all")
    try:
        content_page = fetch_content_page(
            channel_id=channel_id,
            source_type=source_type,
            run_id=run_id,
            search=search_query,
            sort=content_sort,
            page=_requested_page(request),
            page_size=_page_size_from_limit(content_limit),
        )
    except ValueError as error:
        raise Http404("Loại nội dung không hợp lệ.") from error
    total_pages = max(1, ceil(content_page["total"] / content_page["page_size"]))
    return render(request, "insights/content_list.html", {
        "channel": channel,
        "content_page": content_page,
        "source_type": source_type,
        "run_id": run_id or "",
        "total_pages": total_pages,
        "search_query": search_query,
        "content_sort": content_sort,
        "content_limit": content_limit,
    })


@dashboard_access_required
def content_detail(request, source_type: str, content_id: str):
    run_id = _selected_run(request)
    try:
        content = fetch_content_detail(content_id=content_id, source_type=source_type)
    except ValueError as error:
        raise Http404("Loại nội dung không hợp lệ.") from error
    if content is None:
        raise Http404("Không tìm thấy Video/Short trong corpus đang hiển thị.")

    channel = fetch_channel(content["channel_id"], run_id)
    if channel is not None:
        _enrich_channel_intent_metrics([channel], run_id)
    comment_sort = _requested_choice(request, "comment_sort", COMMENT_SORT_OPTIONS, "newest")
    comment_limit = _requested_choice(request, "comment_limit", DISPLAY_LIMIT_OPTIONS, "all")
    comment_label = _requested_choice(request, "comment_label", COMMENT_LABEL_OPTIONS, "all")
    comment_flag = _requested_choice(request, "comment_flag", COMMENT_FLAG_OPTIONS, "all")
    comment_intent = _requested_choice(request, "comment_intent", COMMENT_INTENT_OPTIONS, "all")
    comments_page = fetch_content_comments(
        content_id=content_id,
        source_type=source_type,
        run_id=run_id,
        sort=comment_sort,
        label_filter=comment_label,
        flag_filter=comment_flag,
        intent_filter=comment_intent,
        page=_requested_page(request),
        page_size=_page_size_from_limit(comment_limit),
    )
    comments = comments_page["items"]
    _enrich_comment_intent_metrics(comments, run_id)
    activity = fetch_content_activity(content_id=content_id, source_type=source_type)
    sentiment = fetch_content_sentiment(content_id=content_id, run_id=run_id)
    recommendations = _recommendations_for_context(
        run_id=run_id,
        channel_id=content["channel_id"],
        content_id=content_id,
        source_type=source_type,
        content_title=content["title"],
        content_category=content["category"],
        channel_name=str((channel or {}).get("name") or ""),
    )
    content["duration_display"] = _format_duration(content["duration"])

    chart_data = {
        "activity": {
            "labels": [row["activity_date"] for row in activity],
            "values": [row["comment_count"] for row in activity],
        },
        "sentiment": {
            "labels": ["Tích cực", "Trung lập", "Tiêu cực"],
            "values": [sentiment["POS"], sentiment["NEU"], sentiment["NEG"]],
        },
        "context_risk": {
            "labels": ["Sarcasm", "Mixed sentiment"],
            "values": [sentiment["sarcasm"], sentiment["mixed"]],
        },
    }
    return render(request, "insights/content_detail.html", {
        "channel": channel,
        "content": content,
        "source_type": source_type,
        "run_id": run_id or "",
        "comments": comments,
        "comments_page": comments_page,
        "comment_total_pages": max(1, ceil(comments_page["total"] / comments_page["page_size"])),
        "comment_sort": comment_sort,
        "comment_limit": comment_limit,
        "comment_label": comment_label,
        "comment_flag": comment_flag,
        "comment_intent": comment_intent,
        "recommendations": recommendations,
        "chart_data": chart_data,
        "activity_rows": activity,
        "has_sentiment_data": sum(chart_data["sentiment"]["values"]) > 0,
    })


@dashboard_access_required
def catalog(request):
    category = request.GET.get("category", "").strip()
    marketplace = request.GET.get("marketplace", "").strip().lower()
    gender = request.GET.get("gender", "").strip().lower()
    query = request.GET.get("q", "").strip()
    price_sort = request.GET.get("price_sort", "").strip()
    try:
        products = list(AffiliateProduct.objects.filter(is_active=True))
        if category:
            products = [product for product in products if product.category == category]
        if marketplace:
            products = [product for product in products if product.marketplace_key == marketplace]
        if gender in {"male", "female"}:
            products = [product for product in products if product.gender_key == gender]
        if query:
            needle = query.casefold()
            products = [product for product in products if needle in " ".join((product.name, product.brand, product.category, product.description, product.keywords, product.merchant)).casefold()]
        all_products = list(AffiliateProduct.objects.filter(is_active=True))
        categories = sorted({product.category for product in all_products})
        marketplaces = sorted({product.marketplace_key for product in all_products}, key=lambda key: {"shopee": 0, "lazada": 1, "tiktok_shop": 2, "tiki": 3, "sendo": 4, "cellphones": 5, "thegioididong": 6, "concung": 7, "nguyenkim": 8}.get(key, 9))
        if price_sort in {"price_asc", "price_desc"}:
            products.sort(key=lambda product: product.display_price is None)
            products.sort(key=lambda product: product.display_price or 0, reverse=price_sort == "price_desc")
        page_obj = Paginator(products, 12).get_page(request.GET.get("page", 1))
    except DatabaseError:
        products = []
        categories = []
        marketplaces = []
        page_obj = Paginator([], 12).get_page(1)
    return render(request, "insights/catalog.html", {
        "products": page_obj.object_list,
        "page_obj": page_obj,
        "categories": categories,
        "marketplaces": marketplaces,
        "selected_category": category,
        "selected_marketplace": marketplace,
        "selected_gender": gender,
        "search_query": query,
        "price_sort": price_sort,
    })


@dashboard_access_required
def product_detail(request, product_id):
    product = get_object_or_404(AffiliateProduct, pk=product_id, is_active=True)
    return render(request, "insights/product_detail.html", {"product": product})


@dashboard_access_required
def summary_api(request):
    overview = latest_run_overview() or {}
    run_id = overview.get("run_id")
    search_query = _requested_search(request)
    matching_channel_ids = fetch_matching_channel_ids(
        DEFAULT_COUNTRY,
        search=search_query,
    )
    intent_metrics, _, _ = _assessment_dashboard_data(run_id, matching_channel_ids)
    try:
        assessments = PurchaseIntentAssessment.objects.all()
        if run_id:
            assessments = assessments.filter(run_id=run_id)
        if matching_channel_ids is not None:
            assessments = assessments.filter(channel_id__in=matching_channel_ids)
        eligible_comments = assessments.filter(affiliate_eligible=True).count()
        review_required = assessments.filter(requires_review=True).count()
    except DatabaseError:
        eligible_comments = 0
        review_required = 0
    return JsonResponse({
        "search": search_query,
        "scope": fetch_corpus_scope(DEFAULT_COUNTRY, search=search_query),
        "nlp": overview,
        "intent": intent_metrics,
        "affiliate": {
            "active_products": _active_catalog_count(),
            "eligible_comments": eligible_comments,
            "review_required": review_required,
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
