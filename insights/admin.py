from django.contrib import admin

from .models import AffiliateProduct, AffiliateRecommendation, PurchaseIntentAssessment


@admin.register(AffiliateProduct)
class AffiliateProductAdmin(admin.ModelAdmin):
    list_display = ("name", "category", "brand", "is_active", "catalog_source", "updated_at")
    list_filter = ("category", "is_active", "catalog_source")
    search_fields = ("name", "brand", "keywords", "description")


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
