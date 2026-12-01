from django.urls import path
from django.views.generic import RedirectView
from .views import (
    AboutV2View,
    ApiHowToV2View,
    CostsView,
    ext_forecast_json,
    forecast_list_json,
    kofi_summary,
    kofi_webhook,
    GraphV2View,
    HistoryV2View,
    LimitationsView,
    ModelDetailV2View,
    ProdHealthView,
    StatsV2View,
    healthz,
    robots_txt,
    run_latest_agile,
    run_update,
    stats_plot,
    update_status,
)


def v1_redirect(url):
    return RedirectView.as_view(url=url, permanent=True, query_string=True)


urlpatterns = [
    path("healthz", healthz, name="healthz"),
    path("robots.txt", robots_txt, name="robots_txt"),
    path("update", run_update, name="run_update"),
    path("update/latest_agile", run_latest_agile, name="run_latest_agile"),
    path("update/status", update_status, name="update_status"),
    path("stats/plot/<path:filename>", stats_plot, name="stats_plot"),
    # Classic (v1) pages were switched off on 1 Dec 2026; old links go to the v2 equivalent.
    path("color", v1_redirect("/v2/X/")),
    path("stats", v1_redirect("/v2/stats/")),
    path("api_how_to", v1_redirect("/v2/api_how_to/")),
    path("glossary", v1_redirect("/v2/about/")),
    path("about", v1_redirect("/v2/about/")),
    path("history", v1_redirect("/v2/history/")),
    path("history/", v1_redirect("/v2/history/")),
    path("history/<str:region>/", v1_redirect("/v2/history/%(region)s/")),
    path("v2/", GraphV2View.as_view(), name="graph_v2"),
    path("v2/history/", HistoryV2View.as_view(), name="history_v2"),
    path("v2/history/<str:region>/", HistoryV2View.as_view(), name="history_v2_region"),
    path("v2/stats/", StatsV2View.as_view(), name="stats_v2"),
    path("v2/about/", AboutV2View.as_view(), name="about_v2"),
    path("v2/model/", ModelDetailV2View.as_view(), name="model_detail_v2"),
    path("v2/api_how_to/", ApiHowToV2View.as_view(), name="api_how_to_v2"),
    path("v2/limitations/", LimitationsView.as_view(), name="limitations"),
    path("v2/health/", ProdHealthView.as_view(), name="prod_health"),
    path("v2/costs/", CostsView.as_view(), name="costs"),
    path("webhooks/kofi/", kofi_webhook, name="kofi_webhook"),
    path("webhooks/kofi/summary", kofi_summary, name="kofi_summary"),
    path("v2/forecasts/", forecast_list_json, name="forecast_list_json"),
    path("v2/<str:region>/ext-forecast/", ext_forecast_json, name="ext_forecast_json"),
    path("v2/<str:region>/", GraphV2View.as_view(), name="graph_v2_region"),
    path("<str:region>/", v1_redirect("/v2/%(region)s/")),
    path("", RedirectView.as_view(url="/v2/X/", permanent=False)),
]
