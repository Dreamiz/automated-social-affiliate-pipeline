"""Dashboard access roles and a small reusable view guard.

The built-in Django admin remains the place where a superuser activates users
and assigns the ``Dashboard Viewer`` or ``Dashboard Analyst`` group. Keeping
this policy in code makes Render, Docker and local environments behave alike.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import Group
from django.http import HttpRequest, HttpResponse, HttpResponseForbidden


DASHBOARD_VIEWER_GROUP = "Dashboard Viewer"
DASHBOARD_ANALYST_GROUP = "Dashboard Analyst"
DASHBOARD_GROUP_NAMES = (DASHBOARD_VIEWER_GROUP, DASHBOARD_ANALYST_GROUP)


def ensure_dashboard_roles() -> list[Group]:
    """Create the two non-admin dashboard roles idempotently."""
    return [Group.objects.get_or_create(name=name)[0] for name in DASHBOARD_GROUP_NAMES]


def has_dashboard_access(user: Any) -> bool:
    """Return whether an active user may read dashboard and insight data."""
    if not user.is_authenticated or not user.is_active:
        return False
    return bool(user.is_superuser or user.groups.filter(name__in=DASHBOARD_GROUP_NAMES).exists())


def dashboard_access_required(view_func: Callable[..., HttpResponse]) -> Callable[..., HttpResponse]:
    """Require login plus an admin-issued dashboard role for a view."""

    @login_required
    @wraps(view_func)
    def wrapped(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        if not has_dashboard_access(request.user):
            return HttpResponseForbidden(
                "Tài khoản này chưa được quản trị viên cấp quyền truy cập dashboard."
            )
        return view_func(request, *args, **kwargs)

    return wrapped
