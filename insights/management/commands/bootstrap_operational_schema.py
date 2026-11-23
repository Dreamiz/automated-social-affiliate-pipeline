"""Create the additive ingestion/NLP schema used by the dashboard and Airflow."""

from __future__ import annotations

from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from django.db import connection


class Command(BaseCommand):
    help = "Tạo schema PostgreSQL cho ingestion, NLP run và kết quả sentiment."

    def handle(self, *args, **options):
        if connection.vendor != "postgresql":
            self.stdout.write("Bỏ qua bootstrap schema: database không phải PostgreSQL.")
            return
        schema_path = Path(__file__).resolve().parents[3] / "sql" / "001_operational_schema.sql"
        if not schema_path.exists():
            raise CommandError(f"Không tìm thấy schema: {schema_path}")
        with connection.cursor() as cursor:
            cursor.execute(schema_path.read_text(encoding="utf-8"))
        self.stdout.write(self.style.SUCCESS("Đã kiểm tra/tạo operational schema PostgreSQL."))
