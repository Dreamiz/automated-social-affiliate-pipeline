"""Synchronize documented AccessTrade product APIs into AffiliateProduct."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from insights.models import AffiliateProduct
from insights.services.accesstrade import (
    AccessTradeAPIError,
    AccessTradeClient,
    AccessTradeConfigurationError,
)


class Command(BaseCommand):
    help = (
        "Đồng bộ catalog từ AccessTrade datafeeds/top_products. Chỉ cập nhật record "
        "do AccessTrade sở hữu; không xóa hoặc vô hiệu hóa catalog khác."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--source",
            choices=("datafeeds", "top-products"),
            default="datafeeds",
            help="datafeeds là catalog phân trang; top-products là danh sách nổi bật ngắn.",
        )
        parser.add_argument("--merchant", default="", help="Merchant tùy chọn theo AccessTrade, ví dụ lazada.")
        parser.add_argument("--date-from", default="", help="DD-MM-YYYY, filter tùy chọn của AccessTrade.")
        parser.add_argument("--date-to", default="", help="DD-MM-YYYY, filter tùy chọn của AccessTrade.")
        parser.add_argument("--update-from", default="", help="DD-MM-YYYY; filter update của datafeeds.")
        parser.add_argument("--update-to", default="", help="DD-MM-YYYY; filter update của datafeeds.")
        parser.add_argument("--domain", default="", help="Lọc domain sản phẩm, ví dụ lazada.vn.")
        parser.add_argument("--sku", default="", help="Lọc một SKU sản phẩm cụ thể.")
        parser.add_argument("--page-size", type=int, default=100, help="Số product/trang datafeeds, tối đa 200.")
        parser.add_argument("--max-pages", type=int, default=1, help="Số trang datafeeds tối đa, 0 = tới hết.")
        parser.add_argument("--start-page", type=int, default=1, help="Trang bắt đầu của datafeeds, hữu ích khi đồng bộ theo lô.")
        parser.add_argument("--limit", type=int, default=None, help="Giới hạn số product dùng từ response.")
        parser.add_argument("--dry-run", action="store_true", help="Gọi API và kiểm tra, không ghi database.")

    def handle(self, *args, **options):
        if options["limit"] is not None and options["limit"] < 1:
            raise CommandError("--limit phải lớn hơn 0.")
        if not 1 <= options["page_size"] <= 200:
            raise CommandError("--page-size phải nằm trong khoảng 1..200.")
        if options["max_pages"] < 0:
            raise CommandError("--max-pages phải lớn hơn hoặc bằng 0.")
        if options["start_page"] < 1:
            raise CommandError("--start-page phải từ 1 trở lên.")
        try:
            client = AccessTradeClient.from_environment()
            merchant = str(options["merchant"] or "").strip()
            source = str(options["source"])
            if source == "top-products":
                products = client.fetch_top_products(
                    merchant=merchant,
                    date_from=str(options["date_from"] or "").strip(),
                    date_to=str(options["date_to"] or "").strip(),
                )
            else:
                products = []
                page = options["start_page"]
                max_pages = options["max_pages"]
                last_page = page + max_pages - 1 if max_pages else None
                while last_page is None or page <= last_page:
                    page_products, total = client.fetch_datafeeds(
                        merchant=merchant,
                        page=page,
                        page_size=options["page_size"],
                        update_from=str(options["update_from"] or "").strip(),
                        update_to=str(options["update_to"] or "").strip(),
                        domain=str(options["domain"] or "").strip(),
                        sku=str(options["sku"] or "").strip(),
                    )
                    products.extend(page_products)
                    if not page_products or (total is not None and page * options["page_size"] >= total):
                        break
                    if options["limit"] is not None and len(products) >= options["limit"]:
                        break
                    page += 1
        except (AccessTradeConfigurationError, AccessTradeAPIError) as error:
            raise CommandError(str(error)) from error

        if options["limit"] is not None:
            products = products[:options["limit"]]
        counters = {
            "source": options["source"], "received": len(products), "created": 0,
            "updated": 0, "conflicts": 0, "dry_run": bool(options["dry_run"]),
        }
        synced_at = timezone.now()
        for product in products:
            try:
                existing = AffiliateProduct.objects.get(external_id=product.external_id)
            except AffiliateProduct.DoesNotExist:
                existing = None

            if existing is not None and not existing.catalog_source.startswith("accesstrade"):
                counters["conflicts"] += 1
                self.stderr.write(
                    self.style.WARNING(
                        f"Bỏ qua {product.external_id}: external_id đang thuộc catalog {existing.catalog_source!r}."
                    )
                )
                continue

            defaults = {
                "name": product.name[:255],
                "brand": product.brand[:120],
                "category": product.category[:120],
                "description": product.description,
                "keywords": product.keywords,
                "product_url": product.product_url,
                "affiliate_url": product.affiliate_url,
                "image_url": product.image_url,
                "catalog_source": f"accesstrade_{options['source'].replace('-', '_')}",
                "merchant": product.merchant[:160],
                "price": product.price,
                "discount_price": product.discount_price,
                "currency": "VND",
                "source_payload": product.source_payload,
                "source_synced_at": synced_at,
                "is_active": True,
            }
            if options["dry_run"]:
                counters["updated" if existing else "created"] += 1
                continue
            _, created = AffiliateProduct.objects.update_or_create(
                external_id=product.external_id,
                defaults=defaults,
            )
            counters["created" if created else "updated"] += 1

        self.stdout.write(json.dumps(counters, ensure_ascii=False))
