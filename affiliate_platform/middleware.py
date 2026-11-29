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
