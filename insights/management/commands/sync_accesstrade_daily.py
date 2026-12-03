"""Incrementally sync a daily, multi-marketplace AccessTrade catalog batch."""

from __future__ import annotations

import io
import json
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from insights.models import AffiliateCatalogSyncState


DEFAULT_DOMAINS = (
    "lazada.vn",
    "shopee.vn",
    "tiki.vn",
    "cellphones.com.vn",
    "thegioididong.com",
    "concung.com",
)


class Command(BaseCommand):
    help = "Đồng bộ tuần tự một batch catalog AccessTrade mỗi ngày và lưu cursor theo domain."

    def add_arguments(self, parser):
        parser.add_argument("--target", type=int, default=500, help="Số record tối đa mỗi lần chạy.")
        parser.add_argument("--page-size", type=int, default=50, help="Kích thước mỗi trang, tối đa 200.")
        parser.add_argument("--domains", default=",".join(DEFAULT_DOMAINS), help="Danh sách domain, ngăn cách bằng dấu phẩy.")
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        target = options["target"]
        page_size = options["page_size"]
        domains = tuple(dict.fromkeys(item.strip() for item in options["domains"].split(",") if item.strip()))
        if target < 1:
            raise CommandError("--target phải lớn hơn 0.")
        if not domains:
            raise CommandError("Cần ít nhất một domain.")
        if not 1 <= page_size <= 200:
            raise CommandError("--page-size phải nằm trong khoảng 1..200.")

        received = 0
        batches = []
        index = 0
        while received < target:
            domain = domains[index % len(domains)]
            state, _ = AffiliateCatalogSyncState.objects.get_or_create(domain=domain)
            output = io.StringIO()
            try:
                call_command(
                    "sync_accesstrade_catalog",
                    domain=domain,
                    page_size=page_size,
                    start_page=state.next_page,
                    max_pages=1,
                    dry_run=options["dry_run"],
                    verbosity=0,
                    stdout=output,
                )
            except Exception as error:
                raise CommandError(f"Không đồng bộ được {domain}: {error}") from error

            try:
                result = json.loads(output.getvalue().strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError) as error:
                raise CommandError(f"Không đọc được kết quả đồng bộ {domain}: {output.getvalue()}") from error

            count = int(result.get("received", 0) or 0)
            received += count
            batches.append({"domain": domain, "page": state.next_page, "received": count})
            if not options["dry_run"]:
                state.next_page += 1
                state.last_received = count
                state.last_synced_at = timezone.now()
                state.save(update_fields=("next_page", "last_received", "last_synced_at", "updated_at"))
            if count == 0:
                # Do not spin forever when a feed has reached its end.
                state.next_page = 1
                if not options["dry_run"]:
                    state.save(update_fields=("next_page", "updated_at"))
            index += 1
            if index >= len(domains) and received == 0:
                break

        self.stdout.write(json.dumps({"target": target, "received": received, "batches": batches}, ensure_ascii=False))
