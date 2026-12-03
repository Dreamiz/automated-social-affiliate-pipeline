from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("insights", "0003_affiliate_product_source_metadata")]

    operations = [
        migrations.CreateModel(
            name="AffiliateCatalogSyncState",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("domain", models.CharField(max_length=160, unique=True)),
                ("next_page", models.PositiveIntegerField(default=1)),
                ("last_received", models.PositiveIntegerField(default=0)),
                ("last_synced_at", models.DateTimeField(blank=True, null=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"ordering": ("domain",)},
        ),
    ]
