from django.urls import path

from . import views


urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("catalog/", views.catalog, name="catalog"),
    path("api/summary/", views.summary_api, name="summary_api"),
    path("health/", views.health, name="health"),
]
