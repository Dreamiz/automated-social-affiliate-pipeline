# Generated manually so the dashboard schema is reproducible in Docker/Render.

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="AffiliateProduct",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("external_id", models.CharField(max_length=120, unique=True)),
                ("name", models.CharField(max_length=255)),
                ("brand", models.CharField(blank=True, max_length=120)),
                ("category", models.CharField(db_index=True, max_length=120)),
                ("description", models.TextField(blank=True)),
                ("keywords", models.TextField(help_text="Từ khóa, ngăn cách bằng dấu phẩy; dùng cho content-based matching.")),
                ("product_url", models.URLField(blank=True)),
                ("affiliate_url", models.URLField(blank=True)),
                ("image_url", models.URLField(blank=True)),
                ("catalog_source", models.CharField(default="manual", max_length=80)),
                ("is_active", models.BooleanField(db_index=True, default=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"ordering": ("category", "name")},
        ),
        migrations.CreateModel(
            name="PurchaseIntentAssessment",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("run_id", models.CharField(db_index=True, max_length=120)),
                ("comment_id", models.CharField(max_length=160)),
                ("video_id", models.CharField(blank=True, max_length=160)),
                ("channel_id", models.CharField(blank=True, max_length=160)),
                ("comment_text", models.TextField()),
                ("content_title", models.CharField(blank=True, max_length=500)),
                ("content_category", models.CharField(blank=True, max_length=120)),
                ("final_sentiment", models.CharField(blank=True, max_length=3)),
                ("intent_label", models.CharField(choices=[("READY_TO_BUY", "Sẵn sàng mua"), ("CONSIDERING", "Đang cân nhắc"), ("RESEARCHING", "Đang tìm hiểu"), ("NO_INTENT", "Chưa có ý định mua")], db_index=True, max_length=24)),
                ("intent_score", models.PositiveSmallIntegerField()),
                ("confidence", models.DecimalField(decimal_places=3, max_digits=4)),
                ("affiliate_eligible", models.BooleanField(db_index=True, default=False)),
                ("requires_review", models.BooleanField(db_index=True, default=False)),
                ("evidence", models.JSONField(blank=True, default=dict)),
                ("scorer_version", models.CharField(default="intent-rules-2026.11", max_length=80)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"ordering": ("-intent_score", "-updated_at")},
        ),
        migrations.CreateModel(
            name="AffiliateRecommendation",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("rank", models.PositiveSmallIntegerField()),
                ("relevance_score", models.DecimalField(decimal_places=4, max_digits=5)),
                ("rationale", models.JSONField(blank=True, default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("assessment", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="recommendations", to="insights.purchaseintentassessment")),
                ("product", models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, to="insights.affiliateproduct")),
            ],
            options={"ordering": ("rank", "-relevance_score")},
        ),
        migrations.AddConstraint(
            model_name="purchaseintentassessment",
            constraint=models.UniqueConstraint(fields=("run_id", "comment_id"), name="unique_intent_assessment_per_run_comment"),
        ),
        migrations.AddIndex(
            model_name="purchaseintentassessment",
            index=models.Index(fields=["run_id", "intent_label"], name="insights_pu_run_id_91e646_idx"),
        ),
        migrations.AddIndex(
            model_name="purchaseintentassessment",
            index=models.Index(fields=["affiliate_eligible", "intent_score"], name="insights_pu_affilia_303b22_idx"),
        ),
        migrations.AddConstraint(
            model_name="affiliaterecommendation",
            constraint=models.UniqueConstraint(fields=("assessment", "product"), name="unique_product_recommendation_per_assessment"),
        ),
        migrations.AddConstraint(
            model_name="affiliaterecommendation",
            constraint=models.UniqueConstraint(fields=("assessment", "rank"), name="unique_recommendation_rank_per_assessment"),
        ),
    ]
