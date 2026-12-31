"""Response hardening for the private dashboard."""

from __future__ import annotations

from django.utils.cache import add_never_cache_headers


class PrivateDashboardNoStoreMiddleware:
    """Prevent stale authenticated or authentication pages from browser history.

    A browser's back/forward cache can otherwise redraw a previously viewed
    dashboard after the user logs out.  The server still protects the route,
    but this explicit response policy and the client-side pageshow reload make
    the protected state disappear immediately instead of showing stale data.
    """

    protected_prefixes = ("/accounts/", "/admin/")

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)
        user = getattr(request, "user", None)
        is_authenticated = bool(user and user.is_authenticated)
        is_auth_route = request.path.startswith(self.protected_prefixes)

        if is_authenticated or is_auth_route:
            add_never_cache_headers(response)
            response["Pragma"] = "no-cache"
            response["Expires"] = "0"

        return response


class DemoReadOnlyMiddleware:
    """Enforce read-only access independently of UI and assigned permissions."""
    message = "Chức năng này không thể được thực hiện bởi DemoAccount! Vui lòng liên hệ admin để cấp quyền thực hiện."

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        from django.http import HttpResponseForbidden
        user = getattr(request, "user", None)
        if user and user.is_authenticated and user.get_username() == "DemoAccount":
            path = request.path_info.rstrip("/")
            logout = path in ("/accounts/logout", "/admin/logout")
            unsafe = request.method not in ("GET", "HEAD", "OPTIONS") and not logout
            forbidden_page = path == "/demo-read-only" or (path.startswith("/admin/") and (path.endswith("/add") or path.endswith("/delete") or "password_change" in path))
            if unsafe or forbidden_page:
                return HttpResponseForbidden(self.message, content_type="text/plain; charset=utf-8")
        return self.get_response(request)
