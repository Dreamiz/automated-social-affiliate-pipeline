from dataclasses import replace
from decimal import Decimal
from io import StringIO
from unittest.mock import MagicMock, patch

from django.core.management import call_command
from django.test import TestCase

from insights.models import AffiliateProduct
from insights.services.accesstrade import (
    AccessTradeClient,
    AccessTradeProduct,
    normalise_datafeeds,
    normalise_top_products,
)


def _product() -> AccessTradeProduct:
    return AccessTradeProduct(
        product_id="B076WVGLXS",
        merchant="fado",
        name="Razor Turbo Jetts",
        brand="Razor",
        category="Sports & Outdoors",
        description="Electric heel wheels",
        keywords="Razor, Sports & Outdoors",
        product_url="https://fado.example/product",
        affiliate_url="https://go.example/deep-link",
        image_url="https://images.example/product.jpg",
        price=Decimal("2869795"),
        discount_price=Decimal("2600000"),
        source_payload={"product_id": "B076WVGLXS", "name": "Razor Turbo Jetts"},
    )


def test_normalise_top_products_preserves_documented_product_fields():
    products = normalise_top_products({"data": [{
        "product_id": "B076WVGLXS",
        "name": "Razor Turbo Jetts",
        "brand": "Razor",
        "category_name": "Sports & Outdoors",
        "desc": "Electric heel wheels",
        "link": "https://fado.example/product",
        "aff_link": "https://go.example/deep-link",
        "image": "https://images.example/product.jpg",
        "price": 2869795.0,
        "discount": 2600000.0,
    }]}, merchant="fado")

    assert len(products) == 1
    product = products[0]
    assert product.external_id == "accesstrade:fado:B076WVGLXS"
    assert product.affiliate_url == "https://go.example/deep-link"
    assert product.price == Decimal("2869795.0")
    assert product.discount_price == Decimal("2600000.0")


def test_client_uses_official_token_authentication_and_top_products_path():
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"data": []}'

    opener = MagicMock(return_value=Response())
    client = AccessTradeClient(access_key="not-a-real-key", opener=opener, sleeper=lambda _: None)
    assert client.fetch_top_products(merchant="lazada") == []

    request = opener.call_args.args[0]
    assert request.full_url == "https://api.accesstrade.vn/v1/top_products?merchant=lazada"
    assert request.get_header("Authorization") == "Token not-a-real-key"


def test_normalise_datafeeds_supports_documented_catalog_field_names():
    products = normalise_datafeeds({"data": [{
        "product_id": "sku-1",
        "campaign": "lazada",
        "cate": "Điện tử",
        "name": "Tai nghe Bluetooth",
        "desc": "Tai nghe không dây",
        "url": "https://shop.example/headphones",
        "aff_link": "https://go.example/headphones",
        "image": "https://images.example/headphones.jpg",
        "price": 500000,
        "discount": 450000,
    }], "total": 1})

    assert len(products) == 1
    assert products[0].external_id == "accesstrade:lazada:sku-1"
    assert products[0].category == "Điện tử"
    assert products[0].product_url == "https://shop.example/headphones"


class SyncAccessTradeCatalogTests(TestCase):
    @patch("insights.management.commands.sync_accesstrade_catalog.AccessTradeClient.from_environment")
    def test_default_sync_reads_one_bounded_datafeeds_page(self, from_environment):
        client = MagicMock()
        client.fetch_datafeeds.return_value = ([_product()], 1)
        from_environment.return_value = client

        output = StringIO()
        call_command("sync_accesstrade_catalog", stdout=output)

        client.fetch_datafeeds.assert_called_once_with(
            merchant="", page=1, page_size=100, update_from="", update_to="", domain="", sku="",
        )
        assert AffiliateProduct.objects.get().catalog_source == "accesstrade_datafeeds"
        assert '"source": "datafeeds"' in output.getvalue()

    @patch("insights.management.commands.sync_accesstrade_catalog.AccessTradeClient.from_environment")
    def test_sync_creates_then_updates_only_accesstrade_owned_records(self, from_environment):
        client = MagicMock()
        client.fetch_top_products.return_value = [_product()]
        from_environment.return_value = client

        output = StringIO()
        call_command("sync_accesstrade_catalog", "--source", "top-products", stdout=output)

        record = AffiliateProduct.objects.get(external_id="accesstrade:fado:B076WVGLXS")
        assert record.catalog_source == "accesstrade_top_products"
        assert record.price == Decimal("2869795.00")
        assert record.discount_price == Decimal("2600000.00")
        assert record.source_payload["product_id"] == "B076WVGLXS"
        assert '"created": 1' in output.getvalue()

        updated = replace(_product(), name="Razor Turbo Jetts Updated")
        client.fetch_top_products.return_value = [updated]
        call_command("sync_accesstrade_catalog", "--source", "top-products", stdout=StringIO())
        record.refresh_from_db()
        assert record.name == "Razor Turbo Jetts Updated"

    @patch("insights.management.commands.sync_accesstrade_catalog.AccessTradeClient.from_environment")
    def test_sync_does_not_overwrite_a_non_accesstrade_record_even_on_id_collision(self, from_environment):
        product = _product()
        AffiliateProduct.objects.create(
            external_id=product.external_id,
            name="Manual product",
            category="manual",
            keywords="manual",
            catalog_source="manual",
        )
        client = MagicMock()
        client.fetch_top_products.return_value = [product]
        from_environment.return_value = client

        output = StringIO()
        call_command("sync_accesstrade_catalog", "--source", "top-products", stdout=output, stderr=StringIO())

        record = AffiliateProduct.objects.get(external_id=product.external_id)
        assert record.name == "Manual product"
        assert '"conflicts": 1' in output.getvalue()

    @patch("insights.management.commands.sync_accesstrade_catalog.AccessTradeClient.from_environment")
    def test_dry_run_does_not_persist_catalog_records(self, from_environment):
        client = MagicMock()
        client.fetch_top_products.return_value = [_product()]
        from_environment.return_value = client

        call_command("sync_accesstrade_catalog", "--source", "top-products", "--dry-run", stdout=StringIO())

        assert AffiliateProduct.objects.count() == 0
