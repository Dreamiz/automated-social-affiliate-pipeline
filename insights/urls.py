from django.urls import path

from . import views


urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("priority-comments/", views.priority_comments, name="priority_comments"),
    path("channels/<str:channel_id>/", views.channel_detail, name="channel_detail"),
    path(
        "channels/<str:channel_id>/<str:source_type>/",
        views.channel_content,
        name="channel_content",
    ),
    path(
        "content/<str:source_type>/<str:content_id>/",
        views.content_detail,
        name="content_detail",
    ),
    path("catalog/", views.catalog, name="catalog"),
    path("catalog/<int:product_id>/", views.product_detail, name="product_detail"),
    path("api/channels/suggestions/", views.channel_suggestions, name="channel_suggestions"),
    path("api/catalog/suggestions/", views.product_suggestions, name="product_suggestions"),
    path("api/summary/", views.summary_api, name="summary_api"),
    path("health/", views.health, name="health"),
]
