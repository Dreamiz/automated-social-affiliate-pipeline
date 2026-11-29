# Generated manually so the RAG persistence layer remains reproducible.

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("insights", "0001_initial"),
    ]

    operations = [
        migrations.CreateModel(
            name="ContentRagProfile",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("source_type", models.CharField(choices=[("video", "Video"), ("short", "Short")], max_length=8)),
                ("content_id", models.CharField(max_length=160)),
                ("channel_id", models.CharField(db_index=True, max_length=160)),
                ("content_title", models.CharField(max_length=500)),
                ("content_category", models.CharField(blank=True, max_length=120)),
                ("content_description", models.TextField(blank=True)),
                ("transcript_text", models.TextField(blank=True)),
                ("source_fingerprint", models.CharField(max_length=64)),
                ("profile", models.JSONField(blank=True, default=dict)),
                ("retrieval_version", models.CharField(default="content-rag-catalog-v1", max_length=80)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"ordering": ("source_type", "content_title")},
        ),
        migrations.CreateModel(
            name="ContentRagRecommendation",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("rank", models.PositiveSmallIntegerField()),
                ("relevance_score", models.DecimalField(decimal_places=4, max_digits=5)),
                ("evidence", models.JSONField(blank=True, default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("product", models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, to="insights.affiliateproduct")),
                ("profile", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="retrievals", to="insights.contentragprofile")),
            ],
            options={"ordering": ("rank", "-relevance_score")},
        ),
        migrations.AddConstraint(
            model_name="contentragprofile",
            constraint=models.UniqueConstraint(fields=("source_type", "content_id"), name="unique_rag_profile_per_content"),
        ),
        migrations.AddIndex(
            model_name="contentragprofile",
            index=models.Index(fields=["channel_id", "source_type"], name="insights_ra_channel_4ed3c3_idx"),
        ),
        migrations.AddConstraint(
            model_name="contentragrecommendation",
            constraint=models.UniqueConstraint(fields=("profile", "product"), name="unique_rag_product_per_profile"),
        ),
        migrations.AddConstraint(
            model_name="contentragrecommendation",
            constraint=models.UniqueConstraint(fields=("profile", "rank"), name="unique_rag_rank_per_profile"),
        ),
    ]
