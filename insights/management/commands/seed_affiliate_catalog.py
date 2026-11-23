"""Load a curated affiliate catalog. Real affiliate links are supplied by the owner."""

from __future__ import annotations

import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from insights.models import AffiliateProduct


class Command(BaseCommand):
    help = "Nạp hoặc cập nhật catalog product từ JSON do chủ đồ án quản lý."

    def add_arguments(self, parser):
        parser.add_argument(
            "--catalog",
            type=Path,
            default=Path("data/affiliate_products.sample.json"),
        )

    def handle(self, *args, **options):
        path = options["catalog"].resolve()
        if not path.exists():
            raise CommandError(f"Không tìm thấy catalog: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise CommandError("Catalog JSON phải là một list sản phẩm.")
        count = 0
        for item in payload:
            external_id = str(item.get("external_id") or "").strip()
            name = str(item.get("name") or "").strip()
            if not external_id or not name:
                raise CommandError("Mỗi product cần external_id và name.")
            AffiliateProduct.objects.update_or_create(
                external_id=external_id,
                defaults={
                    "name": name,
                    "brand": str(item.get("brand") or ""),
                    "category": str(item.get("category") or "other"),
                    "description": str(item.get("description") or ""),
                    "keywords": str(item.get("keywords") or ""),
                    "product_url": str(item.get("product_url") or ""),
                    "affiliate_url": str(item.get("affiliate_url") or ""),
                    "image_url": str(item.get("image_url") or ""),
                    "catalog_source": str(item.get("catalog_source") or "manual"),
                    "is_active": bool(item.get("is_active", True)),
                },
            )
            count += 1
        self.stdout.write(self.style.SUCCESS(f"Đã nạp {count} sản phẩm từ {path.name}."))
