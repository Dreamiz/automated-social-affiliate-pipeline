from django.contrib import admin

from .models import (
    AffiliateProduct,
    AffiliateRecommendation,
    ContentRagProfile,
    ContentRagRecommendation,
    PurchaseIntentAssessment,
)


@admin.register(AffiliateProduct)
class AffiliateProductAdmin(admin.ModelAdmin):
    list_display = (
        "name", "category", "merchant", "price", "discount_price", "is_active",
        "catalog_source", "source_synced_at", "updated_at",
    )
    list_filter = ("category", "merchant", "is_active", "catalog_source")
    search_fields = ("name", "brand", "merchant", "keywords", "description")
    readonly_fields = ("source_payload", "source_synced_at", "created_at", "updated_at")


class AffiliateRecommendationInline(admin.TabularInline):
    model = AffiliateRecommendation
    extra = 0
    readonly_fields = ("rank", "relevance_score", "rationale", "created_at")


@admin.register(PurchaseIntentAssessment)
class PurchaseIntentAssessmentAdmin(admin.ModelAdmin):
    list_display = (
        "comment_id",
        "intent_label",
        "intent_score",
        "final_sentiment",
        "affiliate_eligible",
        "requires_review",
        "updated_at",
    )
    list_filter = ("intent_label", "affiliate_eligible", "requires_review", "final_sentiment")
    search_fields = ("comment_id", "comment_text", "content_title", "channel_id")
    readonly_fields = ("evidence", "created_at", "updated_at")
    inlines = (AffiliateRecommendationInline,)


@admin.register(AffiliateRecommendation)
class AffiliateRecommendationAdmin(admin.ModelAdmin):
    list_display = ("assessment", "product", "rank", "relevance_score", "created_at")
    list_select_related = ("assessment", "product")


class ContentRagRecommendationInline(admin.TabularInline):
    model = ContentRagRecommendation
    extra = 0
    readonly_fields = ("rank", "relevance_score", "evidence", "created_at")


@admin.register(ContentRagProfile)
class ContentRagProfileAdmin(admin.ModelAdmin):
    list_display = (
        "source_type", "content_title", "channel_id", "retrieval_version", "updated_at",
    )
    list_filter = ("source_type", "retrieval_version")
    search_fields = ("content_id", "content_title", "content_description", "channel_id")
    readonly_fields = ("source_fingerprint", "profile", "created_at", "updated_at")
    inlines = (ContentRagRecommendationInline,)


@admin.register(ContentRagRecommendation)
class ContentRagRecommendationAdmin(admin.ModelAdmin):
    list_display = ("profile", "product", "rank", "relevance_score", "created_at")
    list_select_related = ("profile", "product")
