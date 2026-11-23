from django.db import models


class AffiliateProduct(models.Model):
    """A manually curated product catalog; affiliate URLs never come from model output."""

    external_id = models.CharField(max_length=120, unique=True)
    name = models.CharField(max_length=255)
    brand = models.CharField(max_length=120, blank=True)
    category = models.CharField(max_length=120, db_index=True)
    description = models.TextField(blank=True)
    keywords = models.TextField(
        help_text="Từ khóa, ngăn cách bằng dấu phẩy; dùng cho content-based matching."
    )
    product_url = models.URLField(blank=True)
    affiliate_url = models.URLField(blank=True)
    image_url = models.URLField(blank=True)
    catalog_source = models.CharField(max_length=80, default="manual")
    is_active = models.BooleanField(default=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("category", "name")

    def __str__(self) -> str:
        return self.name


class PurchaseIntentAssessment(models.Model):
    """An auditable, versioned intent decision for one persisted NLP result."""

    class IntentLabel(models.TextChoices):
        READY_TO_BUY = "READY_TO_BUY", "Sẵn sàng mua"
        CONSIDERING = "CONSIDERING", "Đang cân nhắc"
        RESEARCHING = "RESEARCHING", "Đang tìm hiểu"
        NO_INTENT = "NO_INTENT", "Chưa có ý định mua"

    run_id = models.CharField(max_length=120, db_index=True)
    comment_id = models.CharField(max_length=160)
    video_id = models.CharField(max_length=160, blank=True)
    channel_id = models.CharField(max_length=160, blank=True)
    comment_text = models.TextField()
    content_title = models.CharField(max_length=500, blank=True)
    content_category = models.CharField(max_length=120, blank=True)
    final_sentiment = models.CharField(max_length=3, blank=True)
    intent_label = models.CharField(max_length=24, choices=IntentLabel.choices, db_index=True)
    intent_score = models.PositiveSmallIntegerField()
    confidence = models.DecimalField(max_digits=4, decimal_places=3)
    affiliate_eligible = models.BooleanField(default=False, db_index=True)
    requires_review = models.BooleanField(default=False, db_index=True)
    evidence = models.JSONField(default=dict, blank=True)
    scorer_version = models.CharField(max_length=80, default="intent-rules-2026.11")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=("run_id", "comment_id"),
                name="unique_intent_assessment_per_run_comment",
            )
        ]
        indexes = [
            models.Index(
                fields=("run_id", "intent_label"),
                name="insights_pu_run_id_91e646_idx",
            ),
            models.Index(
                fields=("affiliate_eligible", "intent_score"),
                name="insights_pu_affilia_303b22_idx",
            ),
        ]
        ordering = ("-intent_score", "-updated_at")

    def __str__(self) -> str:
        return f"{self.comment_id}: {self.intent_label} ({self.intent_score})"


class AffiliateRecommendation(models.Model):
    """Content-based product ranking tied to a specific intent assessment."""

    assessment = models.ForeignKey(
        PurchaseIntentAssessment,
        on_delete=models.CASCADE,
        related_name="recommendations",
    )
    product = models.ForeignKey(AffiliateProduct, on_delete=models.PROTECT)
    rank = models.PositiveSmallIntegerField()
    relevance_score = models.DecimalField(max_digits=5, decimal_places=4)
    rationale = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=("assessment", "product"),
                name="unique_product_recommendation_per_assessment",
            ),
            models.UniqueConstraint(
                fields=("assessment", "rank"),
                name="unique_recommendation_rank_per_assessment",
            ),
        ]
        ordering = ("rank", "-relevance_score")

    def __str__(self) -> str:
        return f"#{self.rank} {self.product.name}"
