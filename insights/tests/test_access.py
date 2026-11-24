import os
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management import call_command
from django.test import TestCase

from insights.access import DASHBOARD_ANALYST_GROUP, DASHBOARD_VIEWER_GROUP


class DashboardProvisionCommandTests(TestCase):
    def test_bootstrap_and_provision_commands_create_admin_issued_roles(self):
        call_command("bootstrap_dashboard_roles")
        assert Group.objects.filter(name=DASHBOARD_VIEWER_GROUP).exists()
        assert Group.objects.filter(name=DASHBOARD_ANALYST_GROUP).exists()

        with patch.dict(os.environ, {"DASHBOARD_USER_PASSWORD": "command-test-password"}):
            call_command(
                "provision_dashboard_user",
                "--username",
                "viewer-command",
                "--role",
                "viewer",
            )
            call_command(
                "provision_dashboard_user",
                "--username",
                "admin-command",
                "--role",
                "admin",
            )

        user_model = get_user_model()
        viewer = user_model.objects.get(username="viewer-command")
        admin = user_model.objects.get(username="admin-command")

        assert viewer.is_active is True
        assert viewer.is_staff is False
        assert list(viewer.groups.values_list("name", flat=True)) == [DASHBOARD_VIEWER_GROUP]
        assert admin.is_active is True
        assert admin.is_staff is True
        assert admin.is_superuser is True
