from unittest.mock import patch
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.test import TestCase
from django.urls import reverse
from insights.access import ensure_dashboard_roles, DASHBOARD_VIEWER_GROUP
from insights.models import PurchaseIntentAssessment
from insights.views import _assessment_dashboard_data

class IntentChartFilterTests(TestCase):
    def setUp(self):
        ensure_dashboard_roles()
        user = get_user_model().objects.create_user(username='intent-review', password='x')
        user.groups.add(Group.objects.get(name=DASHBOARD_VIEWER_GROUP))
        self.client.force_login(user)
        for n, label, channel, run in [('1','RESEARCHING','a','r1'),('2','NO_INTENT','a','r1'),('3','RESEARCHING','b','r1'),('4','RESEARCHING','a','r2')]:
            PurchaseIntentAssessment.objects.create(run_id=run, comment_id=n, channel_id=channel, comment_text='Mẫu '+n, intent_label=label, intent_score=20, confidence=0.5)

    def test_chart_drilldown_keeps_run_and_channel_scope(self):
        metrics, rows, total = _assessment_dashboard_data('r1', ['a'], 'RESEARCHING')
        self.assertEqual(total, 2)
        self.assertEqual(metrics['no_intent'], 1)
        self.assertEqual([row.comment_id for row in rows], ['1'])

    @patch('insights.views.fetch_comment_contexts', return_value={})
    @patch('insights.views.fetch_matching_channel_ids', return_value=['a'])
    def test_no_intent_link_displays_matching_comments(self, channels, origins):
        response = self.client.get(reverse('priority_comments'), {'run_id':'r1', 'intent':'NO_INTENT'})
        self.assertContains(response, 'Mẫu 2')
        self.assertNotContains(response, 'Mẫu 1')
        self.assertContains(response, 'Chưa có ý định mua')
