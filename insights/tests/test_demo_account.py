from django.contrib.auth import get_user_model
from django.contrib.auth.models import Permission
from django.core.management import call_command
from django.test import TestCase, override_settings
from unittest.mock import patch

class DemoAccountSecurityTests(TestCase):
    def setUp(self):
        with patch.dict('os.environ', {'DEMO_ACCOUNT_PASSWORD':'Demo1234'}):
            call_command('provision_demo_account', verbosity=0)
        self.user = get_user_model().objects.get(username='DemoAccount')
        self.client.force_login(self.user)

    def test_admin_read_only_and_mutations_denied(self):
        self.assertEqual(self.client.get('/admin/').status_code, 200)
        self.assertEqual(self.client.get('/admin/insights/affiliateproduct/').status_code, 200)
        for path in ['/admin/insights/affiliateproduct/add/', '/demo-read-only/']:
            response = self.client.get(path)
            self.assertEqual(response.status_code, 403)
            self.assertContains(response, 'Chức năng này không thể được thực hiện bởi DemoAccount!', status_code=403)
        self.assertEqual(self.client.post('/admin/insights/affiliateproduct/', {'action':'delete_selected'}).status_code, 403)
        self.assertFalse(self.user.has_perm('insights.add_affiliateproduct'))
        self.assertFalse(self.user.has_perm('insights.change_affiliateproduct'))
        self.assertFalse(self.user.has_perm('insights.delete_affiliateproduct'))
        self.assertEqual(self.client.post('/accounts/logout/').status_code, 302)

    def test_existing_admin_is_not_overwritten(self):
        other = get_user_model().objects.create_superuser(username='another-admin', password='secure')
        self.user.groups.clear()
        with patch.dict('os.environ', {'DEMO_ACCOUNT_PASSWORD':'new'}):
            with self.assertRaises(Exception):
                call_command('provision_demo_account', verbosity=0)
