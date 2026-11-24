"""Provision a dashboard account without putting a password in source code."""

from __future__ import annotations

import os

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand, CommandError

from insights.access import (
    DASHBOARD_ANALYST_GROUP,
    DASHBOARD_VIEWER_GROUP,
    ensure_dashboard_roles,
)


ROLE_TO_GROUP = {
    "viewer": DASHBOARD_VIEWER_GROUP,
    "analyst": DASHBOARD_ANALYST_GROUP,
}


class Command(BaseCommand):
    help = "Create or update an admin-issued dashboard account using a process-only password environment variable."

    def add_arguments(self, parser):
        parser.add_argument("--username", required=True)
        parser.add_argument("--role", choices=("admin", "viewer", "analyst"), required=True)
        parser.add_argument(
            "--password-env",
            default="DASHBOARD_USER_PASSWORD",
            help="Environment variable holding the initial/reset password (default: DASHBOARD_USER_PASSWORD).",
        )
        parser.add_argument(
            "--reset-password",
            action="store_true",
            help="Reset an existing account password using --password-env.",
        )

    def handle(self, *args, **options):
        username = options["username"].strip()
        if not username:
            raise CommandError("--username cannot be empty.")

        user_model = get_user_model()
        user, created = user_model.objects.get_or_create(username=username)
        should_set_password = created or options["reset_password"]
        if should_set_password:
            password = os.getenv(options["password_env"], "")
            if not password:
                raise CommandError(
                    f"Set a non-empty {options['password_env']} environment variable before provisioning."
                )
            user.set_password(password)

        role = options["role"]
        user.is_active = True
        if role == "admin":
            user.is_staff = True
            user.is_superuser = True
            user.groups.clear()
        else:
            ensure_dashboard_roles()
            user.is_staff = False
            user.is_superuser = False
            user.groups.set([Group.objects.get(name=ROLE_TO_GROUP[role])])
        user.save()

        action = "Created" if created else "Updated"
        password_status = "password set" if should_set_password else "password preserved"
        self.stdout.write(self.style.SUCCESS(
            f"{action} dashboard account '{username}' as {role}; {password_status}."
        ))
