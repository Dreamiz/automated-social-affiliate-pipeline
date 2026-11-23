from django.test import TestCase
from django.urls import reverse


class DashboardViewTests(TestCase):
    def test_dashboard_renders_when_no_operational_nlp_tables_exist_yet(self):
        response = self.client.get(reverse("dashboard"))

        assert response.status_code == 200
        assert "Phân tích phản hồi" in response.content.decode()

    def test_health_and_summary_expose_machine_readable_status(self):
        health = self.client.get(reverse("health"))
        summary = self.client.get(reverse("summary_api"))

        assert health.status_code == 200
        assert health.json()["database"] == "connected"
        assert summary.status_code == 200
        assert "affiliate" in summary.json()
