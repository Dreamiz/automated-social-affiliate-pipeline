"""Create the groups used to control private dashboard access."""

from django.core.management.base import BaseCommand

from insights.access import DASHBOARD_GROUP_NAMES, ensure_dashboard_roles


class Command(BaseCommand):
    help = "Create the Dashboard Viewer and Dashboard Analyst groups."

    def handle(self, *args, **options):
        ensure_dashboard_roles()
        self.stdout.write(self.style.SUCCESS(
            "Dashboard roles are ready: " + ", ".join(DASHBOARD_GROUP_NAMES)
        ))
