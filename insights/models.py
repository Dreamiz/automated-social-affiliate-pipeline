from django.db import models


class AffiliateProduct(models.Model):
    """A traceable catalog record; affiliate URLs never come from model output."""

    external_id = models.CharField(max_length=120, unique=True)
    name = models.CharField(max_length=255)
    brand = models.CharField(max_length=120, blank=True)
    category = models.CharField(max_length=120, db_index=True)
    description = models.TextField(blank=True)
    keywords = models.TextField(
        help_text="Từ khóa, ngăn cách bằng dấu phẩy; dùng cho content-based matching."
    )
    product_url = models.URLField(blank=True, max_length=2000)
    affiliate_url = models.URLField(blank=True, max_length=2000)
    image_url = models.URLField(blank=True, max_length=2000)
    catalog_source = models.CharField(max_length=80, default="manual")
    merchant = models.CharField(max_length=160, blank=True)
    price = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)
    discount_price = models.DecimalField(max_digits=14, decimal_places=2, null=True, blank=True)
    currency = models.CharField(max_length=8, default="VND")
    source_payload = models.JSONField(default=dict, blank=True)
    source_synced_at = models.DateTimeField(null=True, blank=True)
    is_active = models.BooleanField(default=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("category", "name")

    def __str__(self) -> str:
        return self.name

    @property
    def marketplace_key(self) -> str:
        values = " ".join(
            str(value or "")
            for value in (
                self.merchant, self.product_url, self.affiliate_url,
                (self.source_payload or {}).get("merchant"),
                (self.source_payload or {}).get("domain"),
            )
        ).lower()
        if "shopee" in values:
            return "shopee"
        if "tiktok" in values or "tik tok" in values:
            return "tiktok_shop"
        if "lazada" in values:
            return "lazada"
        if "tiki" in values:
            return "tiki"
        if "sendo" in values:
            return "sendo"
        if "cellphone" in values:
            return "cellphones"
        if "thegioididong" in values or "tgdd" in values:
            return "thegioididong"
        if "concung" in values:
            return "concung"
        if "nguyenkim" in values:
            return "nguyenkim"
        return "other"

    @property
    def marketplace_label(self) -> str:
        return {"shopee": "Shopee", "lazada": "Lazada", "tiktok_shop": "TikTok Shop", "tiki": "Tiki", "sendo": "Sendo", "cellphones": "CellphoneS", "thegioididong": "Thế Giới Di Động", "concung": "Con Cưng", "nguyenkim": "Nguyễn Kim", "other": "Khác"}[self.marketplace_key]

    @property
    def category_label(self) -> str:
        return {
            "health_and_beauty": "Sức khỏe & làm đẹp",
            "technology": "Công nghệ",
            "electronics": "Điện tử",
            "fashion": "Thời trang",
            "home_and_living": "Nhà cửa & đời sống",
            "books": "Sách & học tập",
            "baby_and_mother": "Mẹ & bé",
            "sports": "Thể thao",
        }.get(self.category, self.category.replace("_", " ").title())

    @property
    def gender_key(self) -> str:
        text = " ".join((self.name, self.description, self.keywords, (self.source_payload or {}).get("gender", ""))).casefold()
        if any(token in text for token in (" nữ", "nữ ", "phụ nữ", "bầu", "mẹ bầu", "sau sinh", "son môi", "váy")):
            return "female"
        if any(token in text for token in (" nam", "nam ", "đàn ông", "nam giới", "râu", "cạo râu")):
            return "male"
        return "all"

    @property
    def gender_label(self) -> str:
        return {"male": "Nam", "female": "Nữ", "all": "Tất cả"}[self.gender_key]

    @property
    def display_price(self):
        return self.discount_price if self.discount_price is not None else self.price

    @property
    def outbound_url(self) -> str:
        return self.affiliate_url or self.product_url

    @property
    def marketplace_url(self) -> str:
        """Customer-facing product page; deep-link tracking URLs may expire."""
        return self.product_url or self.affiliate_url


class AffiliateCatalogSyncState(models.Model):
    """Persistent cursor for incremental, multi-marketplace catalog syncs."""

    domain = models.CharField(max_length=160, unique=True)
    next_page = models.PositiveIntegerField(default=1)
    last_received = models.PositiveIntegerField(default=0)
    last_synced_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("domain",)

    def __str__(self) -> str:
        return f"{self.domain} → page {self.next_page}"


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


class ContentRagProfile(models.Model):
    """A versioned, content-side RAG document for a Video or Short."""

    class SourceType(models.TextChoices):
        VIDEO = "video", "Video"
        SHORT = "short", "Short"

    source_type = models.CharField(max_length=8, choices=SourceType.choices)
    content_id = models.CharField(max_length=160)
    channel_id = models.CharField(max_length=160, db_index=True)
    content_title = models.CharField(max_length=500)
    content_category = models.CharField(max_length=120, blank=True)
    content_description = models.TextField(blank=True)
    transcript_text = models.TextField(blank=True)
    source_fingerprint = models.CharField(max_length=64)
    profile = models.JSONField(default=dict, blank=True)
    retrieval_version = models.CharField(max_length=80, default="content-rag-catalog-v1")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=("source_type", "content_id"),
                name="unique_rag_profile_per_content",
            ),
        ]
        indexes = [
            models.Index(
                fields=("channel_id", "source_type"),
                name="insights_ra_channel_4ed3c3_idx",
            ),
        ]
        ordering = ("source_type", "content_title")

    def __str__(self) -> str:
        return f"{self.source_type}:{self.content_id}"


class ContentRagRecommendation(models.Model):
    """A catalog record retrieved for an auditable content RAG profile."""

    profile = models.ForeignKey(
        ContentRagProfile,
        on_delete=models.CASCADE,
        related_name="retrievals",
    )
    product = models.ForeignKey(AffiliateProduct, on_delete=models.PROTECT)
    rank = models.PositiveSmallIntegerField()
    relevance_score = models.DecimalField(max_digits=5, decimal_places=4)
    evidence = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=("profile", "product"),
                name="unique_rag_product_per_profile",
            ),
            models.UniqueConstraint(
                fields=("profile", "rank"),
                name="unique_rag_rank_per_profile",
            ),
        ]
        ordering = ("rank", "-relevance_score")

    def __str__(self) -> str:
        return f"{self.profile} -> #{self.rank} {self.product.name}"
