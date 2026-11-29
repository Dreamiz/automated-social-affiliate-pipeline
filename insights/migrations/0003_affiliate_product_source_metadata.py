# Generated manually so catalog provenance stays reproducible across environments.

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("insights", "0002_content_rag"),
    ]

    operations = [
        migrations.AlterField(
            model_name="affiliateproduct",
            name="product_url",
            field=models.URLField(blank=True, max_length=2000),
        ),
        migrations.AlterField(
            model_name="affiliateproduct",
            name="affiliate_url",
            field=models.URLField(blank=True, max_length=2000),
        ),
        migrations.AlterField(
            model_name="affiliateproduct",
            name="image_url",
            field=models.URLField(blank=True, max_length=2000),
        ),
        migrations.AddField(
            model_name="affiliateproduct",
            name="merchant",
            field=models.CharField(blank=True, max_length=160),
        ),
        migrations.AddField(
            model_name="affiliateproduct",
            name="price",
            field=models.DecimalField(blank=True, decimal_places=2, max_digits=14, null=True),
        ),
        migrations.AddField(
            model_name="affiliateproduct",
            name="discount_price",
            field=models.DecimalField(blank=True, decimal_places=2, max_digits=14, null=True),
        ),
        migrations.AddField(
            model_name="affiliateproduct",
            name="currency",
            field=models.CharField(default="VND", max_length=8),
        ),
        migrations.AddField(
            model_name="affiliateproduct",
            name="source_payload",
            field=models.JSONField(blank=True, default=dict),
        ),
        migrations.AddField(
            model_name="affiliateproduct",
            name="source_synced_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
    ]
