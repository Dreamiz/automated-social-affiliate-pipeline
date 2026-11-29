"""Authentication views with explicit private-dashboard behaviour."""

from __future__ import annotations

from django.contrib.auth.views import LoginView
from django.utils.decorators import method_decorator
from django.views.decorators.cache import never_cache


@method_decorator(never_cache, name="dispatch")
class DashboardLoginView(LoginView):
    """Redirect a signed-in user instead of rendering a reusable login page."""

    redirect_authenticated_user = True
    template_name = "registration/login.html"
