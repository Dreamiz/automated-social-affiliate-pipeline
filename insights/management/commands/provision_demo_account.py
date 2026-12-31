"""Provision the explicitly public, read-only demonstration account."""
import os
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group, Permission
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

class Command(BaseCommand):
    help = "Create the restricted demo account; password is read from DEMO_ACCOUNT_PASSWORD."

    @transaction.atomic
    def handle(self, *args, **options):
        password = os.environ.get("DEMO_ACCOUNT_PASSWORD", "")
        if not password:
            raise CommandError("DEMO_ACCOUNT_PASSWORD is required")
        model = get_user_model()
        user = model.objects.filter(username="DemoAccount").first()
        group, _ = Group.objects.get_or_create(name="Dashboard Demo")
        if user and (user.is_superuser or not user.groups.filter(pk=group.pk).exists()):
            raise CommandError("DemoAccount already exists and is not the managed demo account")
        if user is None:
            user = model(username="DemoAccount")
        user.is_active = True
        user.is_staff = True
        user.is_superuser = False
        user.set_password(password)
        user.save()
        group.permissions.set(Permission.objects.filter(content_type__app_label="insights", codename__startswith="view_"))
        viewer, _ = Group.objects.get_or_create(name="Dashboard Viewer")
        user.groups.set([group, viewer])
        user.user_permissions.clear()
        self.stdout.write(self.style.SUCCESS("DemoAccount provisioned with read-only permissions."))
