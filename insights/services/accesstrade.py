"""Official AccessTrade Publisher API client for a traceable affiliate catalog.

The client reads documented ``datafeeds`` or ``top_products`` catalog endpoints.
It never generates affiliate URLs, and credentials are read from environment
variables instead of source code or the database.
"""

from __future__ import annotations

import json
import os
import time
from hashlib import sha256
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://api.accesstrade.vn"
DEFAULT_DATAFEEDS_PATH = "/v1/datafeeds"
DEFAULT_TOP_PRODUCTS_PATH = "/v1/top_products"


class AccessTradeConfigurationError(RuntimeError):
    """The publisher access key or endpoint configuration is missing/unsafe."""


class AccessTradeAPIError(RuntimeError):
    """AccessTrade did not return a usable response."""


def _text(value: object) -> str:
    return str(value or "").strip()


def _safe_http_url(value: object) -> str:
    candidate = _text(value)
    parsed = urlparse(candidate)
    return candidate if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def _money(value: object) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        return Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None


def _keyword_text(*parts: object) -> str:
    values: list[str] = []
    for part in parts:
        value = _text(part)
        if value and value not in values:
            values.append(value)
    return ", ".join(values)


def _infer_category(name: str, description: str, domain: object) -> str:
    """Give feeds without a category a useful, explainable UI bucket."""
    text = f"{name} {description} {_text(domain)}".casefold()
    rules = (
        ("health_and_beauty", ("sức khỏe", "khẩu trang", "nhiệt kế", "đường huyết", "dầu cù là", "mỹ phẩm", "mang thai", "bầu", "rạn", "kem", "lotion")),
        ("technology", ("điện thoại", "iphone", "vivo", "bàn phím", "chuột", "gaming", "apple watch", "sạc", "tivi", "tivi", "hub", "film fujifilm")),
        ("fashion", ("áo", "quần", "váy", "giày", "túi", "quần lót")),
        ("books", ("sách", "ielts", "toeic", "toefl", "listening", "reading")),
        ("baby_and_mother", ("em bé", "bình sữa", "súc rửa bình", "cho bé", "hút mũi", "pigeon", "kuku")),
        ("sports", ("xe đạp", "sên xích", "ghi đông", "shimano")),
        ("home_and_living", ("chén", "gối", "bình ủ", "giá treo")),
    )
    for category, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return category
    return "other"


@dataclass(frozen=True)
class AccessTradeProduct:
    """Normalized documented AccessTrade product catalog entry."""

    product_id: str
    merchant: str
    name: str
    brand: str
    category: str
    description: str
    keywords: str
    product_url: str
    affiliate_url: str
    image_url: str
    price: Decimal | None
    discount_price: Decimal | None
    source_payload: dict[str, Any]

    @property
    def external_id(self) -> str:
        # Product IDs are only unique within a merchant/feed in practice.
        # Namespace them so a manual catalog ID can never be accidentally
        # interpreted as AccessTrade-owned.
        merchant = self.merchant or "catalog"
        value = f"accesstrade:{merchant}:{self.product_id}"
        if len(value) <= 120:
            return value
        # Keep the database key within its schema limit while retaining the
        # exact merchant/product identifiers in source_payload.
        digest = sha256(value.encode("utf-8")).hexdigest()
        return f"accesstrade:sha256:{digest}"


def _normalise_products(
    payload: Mapping[str, Any],
    *,
    merchant: str = "",
) -> list[AccessTradeProduct]:
    """Map documented catalog responses into records without inventing data."""
    records = payload.get("data")
    if not isinstance(records, list):
        raise AccessTradeAPIError("AccessTrade response thiếu trường data dạng danh sách.")

    normalized: list[AccessTradeProduct] = []
    for raw in records:
        if not isinstance(raw, Mapping):
            continue
        product_id = _text(raw.get("product_id")) or _text(raw.get("sku"))
        name = _text(raw.get("name"))
        if not product_id or not name:
            # A catalog entry without a stable source key cannot be safely
            # upserted, therefore it is intentionally ignored.
            continue
        record_merchant = _text(raw.get("merchant")) or _text(raw.get("campaign")) or merchant
        product_url = _safe_http_url(raw.get("url")) or _safe_http_url(raw.get("link"))
        affiliate_url = _safe_http_url(raw.get("aff_link"))
        if name.casefold() == "title" and not product_url and not affiliate_url:
            continue
        raw_category = (
            _text(raw.get("category_name"))
            or _text(raw.get("cate"))
            or _text(raw.get("product_category"))
        )
        description = _text(raw.get("desc")) or _text(raw.get("short_desc"))
        category = raw_category or _infer_category(name, description, raw.get("domain"))
        normalized.append(AccessTradeProduct(
            product_id=product_id,
            merchant=record_merchant,
            name=name,
            brand=_text(raw.get("brand")),
            category=category,
            description=description,
            keywords=_keyword_text(
                raw.get("brand"), raw.get("category_name"), raw.get("cate"), raw.get("product_category"),
            ),
            product_url=product_url,
            affiliate_url=affiliate_url,
            image_url=_safe_http_url(raw.get("image")),
            price=_money(raw.get("price")),
            discount_price=_money(raw.get("discount")),
            source_payload=dict(raw),
        ))
    return normalized


def normalise_top_products(
    payload: Mapping[str, Any],
    *,
    merchant: str = "",
) -> list[AccessTradeProduct]:
    """Normalize the documented ``top_products`` response."""
    return _normalise_products(payload, merchant=merchant)


def normalise_datafeeds(
    payload: Mapping[str, Any],
    *,
    merchant: str = "",
) -> list[AccessTradeProduct]:
    """Normalize the documented paginated ``datafeeds`` response."""
    return _normalise_products(payload, merchant=merchant)


@dataclass(frozen=True)
class AccessTradeClient:
    """Small stdlib client so the Render web image gains no HTTP dependency."""

    access_key: str
    base_url: str = DEFAULT_BASE_URL
    datafeeds_path: str = DEFAULT_DATAFEEDS_PATH
    top_products_path: str = DEFAULT_TOP_PRODUCTS_PATH
    timeout_seconds: float = 20.0
    max_attempts: int = 3
    opener: Callable[..., Any] = urlopen
    sleeper: Callable[[float], None] = time.sleep

    @classmethod
    def from_environment(cls) -> "AccessTradeClient":
        access_key = _text(os.getenv("ACCESSTRADE_ACCESS_KEY"))
        if not access_key:
            raise AccessTradeConfigurationError(
                "Thiếu ACCESSTRADE_ACCESS_KEY. Lấy Access Key trong Publisher Profile của AccessTrade, "
                "đặt vào .env/secret manager rồi chạy lại."
            )
        base_url = _text(os.getenv("ACCESSTRADE_API_BASE_URL")) or DEFAULT_BASE_URL
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise AccessTradeConfigurationError("ACCESSTRADE_API_BASE_URL phải là HTTP(S) URL hợp lệ.")
        datafeeds_path = _text(os.getenv("ACCESSTRADE_DATAFEEDS_PATH")) or DEFAULT_DATAFEEDS_PATH
        top_products_path = _text(os.getenv("ACCESSTRADE_TOP_PRODUCTS_PATH")) or DEFAULT_TOP_PRODUCTS_PATH
        if not datafeeds_path.startswith("/") or not top_products_path.startswith("/"):
            raise AccessTradeConfigurationError(
                "ACCESSTRADE_DATAFEEDS_PATH và ACCESSTRADE_TOP_PRODUCTS_PATH phải bắt đầu bằng '/'."
            )
        try:
            timeout_seconds = float(os.getenv("ACCESSTRADE_TIMEOUT_SECONDS", "20"))
        except ValueError as error:
            raise AccessTradeConfigurationError("ACCESSTRADE_TIMEOUT_SECONDS phải là một số.") from error
        return cls(
            access_key=access_key,
            base_url=base_url.rstrip("/"),
            datafeeds_path=datafeeds_path,
            top_products_path=top_products_path,
            timeout_seconds=max(1.0, timeout_seconds),
        )

    def _request_json(self, *, path: str, params: Mapping[str, str]) -> dict[str, Any]:
        query = urlencode({key: value for key, value in params.items() if value})
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{query}"
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Authorization": f"Token {self.access_key}",
                "User-Agent": "AutomatedPipelineSystem/1.0 (AccessTrade catalog sync)",
            },
            method="GET",
        )
        retriable_codes = {429, 500, 502, 503, 504}
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                with self.opener(request, timeout=self.timeout_seconds) as response:
                    raw_body = response.read().decode("utf-8")
                payload = json.loads(raw_body)
                if not isinstance(payload, dict):
                    raise AccessTradeAPIError("AccessTrade response không phải JSON object.")
                return payload
            except HTTPError as error:
                last_error = error
                if error.code not in retriable_codes or attempt == self.max_attempts:
                    raise AccessTradeAPIError(
                        f"AccessTrade API trả HTTP {error.code}; catalog không được thay đổi."
                    ) from error
            except (URLError, TimeoutError, json.JSONDecodeError) as error:
                last_error = error
                if attempt == self.max_attempts:
                    raise AccessTradeAPIError(
                        "Không thể đọc phản hồi AccessTrade; catalog không được thay đổi."
                    ) from error
            if attempt < self.max_attempts:
                self.sleeper(min(4.0, float(2 ** (attempt - 1))))
        raise AccessTradeAPIError("Không thể gọi AccessTrade API.") from last_error

    def fetch_top_products(
        self,
        *,
        merchant: str = "",
        date_from: str = "",
        date_to: str = "",
    ) -> list[AccessTradeProduct]:
        payload = self._request_json(path=self.top_products_path, params={
            "merchant": merchant,
            "date_from": date_from,
            "date_to": date_to,
        })
        return normalise_top_products(payload, merchant=merchant)

    def fetch_datafeeds(
        self,
        *,
        merchant: str = "",
        page: int = 1,
        page_size: int = 100,
        update_from: str = "",
        update_to: str = "",
        domain: str = "",
        sku: str = "",
    ) -> tuple[list[AccessTradeProduct], int | None]:
        """Read one documented Datafeeds page (maximum allowed page size: 200)."""
        if page < 1:
            raise AccessTradeConfigurationError("Datafeeds page phải từ 1 trở lên.")
        if not 1 <= page_size <= 200:
            raise AccessTradeConfigurationError("Datafeeds page size phải nằm trong khoảng 1..200.")
        payload = self._request_json(path=self.datafeeds_path, params={
            "campaign": merchant,
            "page": str(page),
            "limit": str(page_size),
            "update_from": update_from,
            "update_to": update_to,
            "domain": domain,
            "sku": sku,
        })
        total_raw = payload.get("total")
        try:
            total = int(total_raw) if total_raw is not None else None
        except (TypeError, ValueError):
            total = None
        return normalise_datafeeds(payload, merchant=merchant), total
