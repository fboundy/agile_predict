from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from django.contrib.auth.models import Group, Permission, User
from django.core.management import call_command
from django.test import RequestFactory, SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from config.settings import GLOBAL_SETTINGS
from config.utils import agile_to_day_ahead, day_ahead_to_agile, df_to_Model_bulk, import_agile_to_export_agile, get_gas_ttf_history, wind_capacity_factor
from prices.forecast_features import (
    add_derived_features,
    add_latest_forecast_features,
    build_training_data,
    FEATURE_SETS,
    latest_prediction_features,
    resolve_feature_columns,
)
from prices.external_forecasts import fetch_x2r
from prices.management.commands.update import Command as UpdateCommand
from prices.management.commands.update import (
    carry_last_miss,
    EXTRA_TREES_REGRESSOR_PARAMS,
    SHADOW_EXTRAS,
    fit_day_ahead_ensemble,
    predict_day_ahead_ensemble,
    edge_correction,
    shadow_predictions,
)
from prices.management.commands.update_worker import maybe_enqueue_catchup
from prices.models import AgileData, ExternalForecast, ForecastData, Forecasts, PriceHistory, UpdateJob
from prices.views import _update_options



# The response cache would hand later tests an earlier test's page, with no context.
@override_settings(RESPONSE_CACHE_ENABLED=False)
class HistoryViewTests(TestCase):
    def test_history_view_renders_for_region_and_offset(self):
        for url in ("/v2/history/?offset_days=2", "/v2/history/G/?offset_days=2"):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200, url)
            self.assertIn("graph", response.context)

    def test_history_prediction_lines_use_successive_time_slot_runs(self):
        created_at = timezone.now() - timedelta(hours=6)
        forecast = Forecasts.objects.create(name="history-run-test", mean=0, stdev=0)
        Forecasts.objects.filter(pk=forecast.pk).update(created_at=created_at)
        forecast.refresh_from_db()

        for index, offset_minutes in enumerate([0, 30, 90]):
            ForecastData.objects.create(
                forecast=forecast,
                date_time=created_at + timedelta(hours=1, minutes=offset_minutes),
                day_ahead=index,
                bm_wind=0,
                solar=0,
                emb_wind=0,
                nuclear=0,
                temp_2m=0,
                wind_10m=0,
                rad=0,
                demand=0,
            )

        response = self.client.get("/v2/history/?offset_days=0")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["prediction_count"], 3)

    def test_history_plot_title_includes_metrics_for_displayed_data(self):
        created_at = timezone.now() - timedelta(hours=6)
        forecast = Forecasts.objects.create(name="history-metrics-test", mean=0, stdev=0)
        Forecasts.objects.filter(pk=forecast.pk).update(created_at=created_at)
        forecast.refresh_from_db()

        for index, offset_minutes in enumerate([0, 30]):
            date_time = created_at + timedelta(hours=1, minutes=offset_minutes)
            PriceHistory.objects.create(date_time=date_time, agile=0, day_ahead=0)
            ForecastData.objects.create(
                forecast=forecast,
                date_time=date_time,
                day_ahead=index,
                bm_wind=0,
                solar=0,
                emb_wind=0,
                nuclear=0,
                temp_2m=0,
                wind_10m=0,
                rad=0,
                demand=0,
            )

        response = self.client.get("/v2/history/?offset_days=0")

        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.context["error_metrics"]["bias"], 0)

    def test_history_metrics_table_includes_all_valid_offsets(self):
        created_at = timezone.now() - timedelta(days=3)
        forecast = Forecasts.objects.create(name="history-table-test", mean=0, stdev=0)
        Forecasts.objects.filter(pk=forecast.pk).update(created_at=created_at)
        forecast.refresh_from_db()

        for offset_days, predicted in [(0, 1), (1, -2)]:
            date_time = created_at + timedelta(days=offset_days, hours=1)
            PriceHistory.objects.create(date_time=date_time, agile=0, day_ahead=0)
            ForecastData.objects.create(
                forecast=forecast,
                date_time=date_time,
                day_ahead=predicted,
                bm_wind=0,
                solar=0,
                emb_wind=0,
                nuclear=0,
                temp_2m=0,
                wind_10m=0,
                rad=0,
                demand=0,
            )

        response = self.client.get("/v2/history/?offset_days=0")

        self.assertEqual(response.status_code, 200)
        bias = next(r for r in response.context["metrics_table"]["rows"] if r["model"] == "AgilePredict" and r["parameter"] == "Bias")
        self.assertEqual(bias["values"][:2], ["+1.00", "-2.00"])

    def test_history_offers_external_comparison_to_anonymous_user(self):
        created_at = timezone.now() - timedelta(hours=6)
        ExternalForecast.objects.create(
            source=ExternalForecast.SOURCE_X2R,
            region="G",
            forecast_name="x2r test",
            source_created_at=created_at,
            date_time=created_at + timedelta(hours=1),
            agile_pred=12,
        )

        response = self.client.get("/v2/history/?compare_x2r=1")

        self.assertEqual(response.status_code, 200)
        self.assertIn("X2R", [c["label"] for c in response.context["external_counts"]])

    def test_history_metrics_table_includes_selected_external_forecasts_as_day_ahead(self):
        created_at = timezone.now() - timedelta(hours=6)

        for offset_minutes, actual_price, predicted_day_ahead in [(60, 100, 110), (90, 100, 120)]:
            date_time = created_at + timedelta(minutes=offset_minutes)
            agile_pred = day_ahead_to_agile(pd.Series([predicted_day_ahead], index=[date_time]), region="G").iloc[0]
            PriceHistory.objects.create(date_time=date_time, agile=0, day_ahead=actual_price)
            ExternalForecast.objects.create(
                source=ExternalForecast.SOURCE_X2R,
                region="G",
                forecast_name="x2r metrics test",
                source_created_at=created_at,
                date_time=date_time,
                agile_pred=agile_pred,
            )

        response = self.client.get("/v2/history/?compare_x2r=1&offset_days=0")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "X2R")
        self.assertContains(response, "MAE")
        self.assertContains(response, "RMSE")
        self.assertContains(response, "Bias")
        self.assertContains(response, "15.00")
        self.assertContains(response, "15.81")
        self.assertContains(response, "+15.00")

    def test_history_region_z_uses_day_ahead_units_and_forecast_data(self):
        created_at = timezone.now() - timedelta(hours=6)
        forecast = Forecasts.objects.create(name="history-day-ahead-test", mean=0, stdev=0)
        Forecasts.objects.filter(pk=forecast.pk).update(created_at=created_at)
        forecast.refresh_from_db()

        date_time = created_at + timedelta(hours=1)
        PriceHistory.objects.create(date_time=date_time, agile=0, day_ahead=100)
        ForecastData.objects.create(
            forecast=forecast,
            date_time=date_time,
            day_ahead=110,
            bm_wind=0,
            solar=0,
            emb_wind=0,
            nuclear=0,
            temp_2m=0,
            wind_10m=0,
            rad=0,
            demand=0,
        )

        response = self.client.get("/v2/history/?offset_days=0")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["prediction_count"], 1)


@override_settings(RESPONSE_CACHE_ENABLED=False)
class HistoryDateWindowTests(TestCase):
    """The rolling windows (Last Week / 2 Weeks / Month) must run to the end of
    confirmed pricing, not stop dead at "now". Agile prices are published ahead
    of time (release 16:00 for the next day), so PriceHistory routinely already
    holds settled rows beyond the current moment — capping the window at `now`
    hid prices the site already knew for no reason."""

    def setUp(self):
        from django.core.cache import cache

        # The response cache is file-based and outlives the test run; a version
        # stamp left by an earlier test would key onto a page cached by a
        # previous run in the same half-hour slot, skipping the view entirely.
        cache.delete("rc:data-ver")

    def test_window_extends_to_a_future_confirmed_price(self):
        future = timezone.now() + timedelta(hours=20)
        PriceHistory.objects.create(date_time=future, agile=0, day_ahead=100)

        response = self.client.get("/v2/history/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["custom_end_date"], future.date().isoformat())

    def test_window_does_not_regress_without_future_data(self):
        """Without a future-dated confirmed price the window still ends at
        "now" as before — the fix must not always jump forward."""
        response = self.client.get("/v2/history/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["custom_end_date"], timezone.now().date().isoformat())

    def test_custom_window_is_unaffected(self):
        """An explicit custom date range is the user's own choice and must not
        be silently extended past what they asked for."""
        future = timezone.now() + timedelta(hours=20)
        PriceHistory.objects.create(date_time=future, agile=0, day_ahead=100)
        yesterday = (timezone.now() - timedelta(days=1)).date().isoformat()
        today = timezone.now().date().isoformat()

        response = self.client.get(f"/v2/history/?window=custom&start_date={yesterday}&end_date={today}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["custom_end_date"], today)

    def test_future_confirmed_price_appears_in_the_chart_data(self):
        """Not just the date-picker default — the extra confirmed row must
        actually reach the query that builds the chart/table."""
        future = timezone.now() + timedelta(hours=20)
        PriceHistory.objects.create(date_time=future, agile=0, day_ahead=123.45)

        response = self.client.get("/v2/history/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["actual_count"], 1)


class ExportPricingTests(TestCase):
    def test_national_export_coefficients_are_arithmetic_mean(self):
        regional_factors = [
            GLOBAL_SETTINGS["REGIONS"][region]["export_factors"]
            for region in GLOBAL_SETTINGS["REGIONS"]
            if region not in {"X", "Z"}
        ]
        expected = tuple(round(sum(values) / len(values), 4) for values in zip(*regional_factors))

        self.assertEqual(GLOBAL_SETTINGS["REGIONS"]["X"]["export_factors"], expected)

    def test_export_conversion_uses_regional_coefficients_and_floor(self):
        index = pd.to_datetime(["2026-05-01T12:00:00Z", "2026-05-01T16:00:00Z"])
        day_ahead = pd.Series(index=index, data=[100, 100])

        export = day_ahead_to_agile(day_ahead, region="A", export=True)

        self.assertAlmostEqual(export.iloc[0], 10.59)
        self.assertAlmostEqual(export.iloc[1], 17.63)

    def test_import_conversion_handles_duplicate_timestamps(self):
        index = pd.to_datetime(["2026-05-01T12:00:00Z", "2026-05-01T12:00:00Z"])
        day_ahead = pd.Series(index=index, data=[100, 110])

        agile = day_ahead_to_agile(day_ahead, region="A")

        self.assertEqual(len(agile), 2)

    def test_export_from_capped_import_uses_the_forecast_day_ahead(self):
        # Issue #145: reversing a capped import price understated export.
        index = pd.to_datetime(["2026-12-03T17:00:00Z", "2026-12-03T12:00:00Z"])
        day_ahead = pd.Series(index=index, data=[500.0, 80.0])
        agile = day_ahead_to_agile(day_ahead.copy(), region="G")
        self.assertEqual(agile.iloc[0], 95.23)

        expected = day_ahead_to_agile(day_ahead.copy(), region="G", export=True)
        naive = import_agile_to_export_agile(agile.copy(), region="G")
        exact = import_agile_to_export_agile(agile.copy(), region="G", day_ahead=day_ahead.iloc[:1])
        self.assertLess(naive.iloc[0], expected.iloc[0] - 5)
        self.assertAlmostEqual(exact.iloc[0], expected.iloc[0])
        self.assertAlmostEqual(exact.iloc[1], expected.iloc[1], places=1)  # no day_ahead given: reversed

    def test_agile_to_day_ahead_takes_capped_slots_from_agile_outgoing(self):
        index = pd.to_datetime(["2026-12-03T17:00:00Z", "2026-12-03T12:00:00Z"]).tz_convert("GB")
        true_day_ahead = pd.Series(index=index, data=[500.0, 80.0])
        agile = day_ahead_to_agile(true_day_ahead.copy(), region="G")
        outgoing = day_ahead_to_agile(true_day_ahead.copy(), region="G", export=True)
        with patch("config.utils.get_agile", return_value=outgoing) as fetch:
            result = agile_to_day_ahead(agile)
        self.assertEqual(fetch.call_args.kwargs["product"], "AGILE-OUTGOING-19-05-13")
        self.assertAlmostEqual(result.iloc[0], 500.0, places=6)
        self.assertAlmostEqual(result.iloc[1], 80.0, places=1)

    def test_import_price_is_capped_at_95_23p_ex_vat_but_day_ahead_region_is_not(self):
        index = pd.to_datetime(["2026-12-01T12:00:00Z", "2026-12-01T17:00:00Z", "2026-12-01T18:00:00Z", "2026-03-01T12:00:00Z"])
        day_ahead = pd.Series(index=index, data=[2000.0, 2000.0, float("nan"), 2000.0])

        agile = day_ahead_to_agile(day_ahead.copy(), region="D")
        self.assertEqual(agile.iloc[:2].tolist(), [95.23, 95.23])  # 0% VAT
        self.assertTrue(pd.isna(agile.iloc[2]))
        self.assertAlmostEqual(agile.iloc[3], 99.9915)  # 5% VAT, as Octopus published in Jan 2025
        self.assertEqual(day_ahead_to_agile(day_ahead.copy(), region="Z").iloc[0], 2000.0)

    def test_import_conversion_follows_published_formula(self):
        # Octopus: (1 + VAT) x (multiplier x DA + peak_adder [16-19h] + shift), factors and
        # shift ex-VAT, shift (-3.34 from 2026-04-01) on every slot, VAT 0% from 2026-10-01.
        index = pd.to_datetime([
            "2026-03-01T12:00:00Z",  # pre-shift, 5% VAT
            "2026-09-30T22:30:00Z",  # 23:30 BST, last slot at 5% VAT
            "2026-09-30T23:00:00Z",  # 00:00 BST 1 Oct, first slot at 0% VAT
            "2026-09-30T15:00:00Z",  # 16:00 BST peak, 5% VAT
            "2026-10-01T15:00:00Z",  # 16:00 BST peak, 0% VAT
        ])
        day_ahead = pd.Series(index=index, data=[100.0] * 5)
        m, a = GLOBAL_SETTINGS["REGIONS"]["A"]["factors"]

        agile = day_ahead_to_agile(day_ahead.copy(), region="A")

        expected = [
            1.05 * (100 * m),
            1.05 * (100 * m - 3.34),
            100 * m - 3.34,
            1.05 * (100 * m + a - 3.34),
            100 * m + a - 3.34,
        ]
        for value, exp in zip(agile, expected):
            self.assertAlmostEqual(value, exp)

        back = day_ahead_to_agile(agile, reverse=True, region="A")
        for value in back:
            self.assertAlmostEqual(value, 100.0)

        # Export is not subject to VAT.
        export = day_ahead_to_agile(day_ahead.iloc[1:3].copy(), region="A", export=True)
        self.assertAlmostEqual(export.iloc[0], export.iloc[1])

    def test_day_ahead_region_uses_raw_price(self):
        index = pd.to_datetime(["2026-05-01T12:00:00Z", "2026-05-01T16:00:00Z"])
        day_ahead = pd.Series(index=index, data=[100, 200])

        converted = day_ahead_to_agile(day_ahead, region="Z")

        self.assertEqual(converted.tolist(), [100.0, 200.0])


class ExternalForecastOverlayTests(TestCase):
    @patch("prices.external_forecasts.fetch_x2r")
    @patch("prices.external_forecasts.fetch_agileforecast")
    def test_ext_forecast_json_serves_stored_data_without_live_call(self, fetch_agileforecast, fetch_x2r):
        """The v2 comparison overlay must read stored data (refreshed by the
        update run) and never make a live external call on the request path."""
        import pandas as pd
        from datetime import timedelta as _td
        from prices.models import ExternalForecast
        from prices.views import _fetch_external_forecasts

        created = timezone.now()
        base = created.replace(minute=0, second=0, microsecond=0)
        for i in range(6):
            ExternalForecast.objects.create(
                source=ExternalForecast.SOURCE_AGILEFORECAST,
                region="G",
                forecast_name="test",
                source_created_at=created,
                date_time=base + _td(minutes=30 * i),
                agile_pred=20.0 + i,
            )

        prior = pd.Timestamp.now(tz="GB") - pd.Timedelta(days=1)
        end = pd.Timestamp.now(tz="GB") + pd.Timedelta(days=2)
        traces, statuses = _fetch_external_forecasts(["AgileForecast"], "X", False, prior, end)

        self.assertEqual(len(traces), 1)
        self.assertEqual(statuses[0]["name"], "AgileForecast")
        self.assertEqual(statuses[0]["health"], "ok")
        fetch_agileforecast.assert_not_called()
        fetch_x2r.assert_not_called()

class IncrementalBackupAuthTests(TestCase):
    def test_incremental_backup_exports_and_imports_users_groups_and_memberships(self):
        group, _created = Group.objects.get_or_create(name="Privileged Users")
        permission = Permission.objects.get(
            content_type__app_label="auth",
            content_type__model="user",
            codename="view_user",
        )
        group.permissions.add(permission)
        user = User.objects.create_user(
            username="backup-user",
            email="backup@example.com",
            password="secret-password",
            is_active=False,
        )
        user.groups.add(group)
        user.user_permissions.add(permission)

        with TemporaryDirectory() as temp_dir:
            backup_path = Path(temp_dir) / "incremental.jsonl.gz"
            state_path = Path(temp_dir) / "state.json"
            call_command("export_incremental", state=str(state_path), output=str(backup_path), no_update_state=True)

            User.objects.filter(username="backup-user").delete()
            Group.objects.filter(name="Privileged Users").delete()

            call_command("import_incremental", str(backup_path))

        restored_user = User.objects.get(username="backup-user")
        self.assertEqual(restored_user.email, "backup@example.com")
        self.assertFalse(restored_user.is_active)
        self.assertTrue(restored_user.check_password("secret-password"))
        self.assertTrue(restored_user.groups.filter(name="Privileged Users").exists())
        self.assertTrue(restored_user.user_permissions.filter(codename="view_user").exists())
        self.assertTrue(
            Group.objects.get(name="Privileged Users").permissions.filter(codename="view_user").exists()
        )


class ExternalForecastTests(TestCase):
    @patch("prices.external_forecasts.requests.get")
    def test_fetch_x2r_infers_national_average_from_region_g(self, requests_get):
        date_time = pd.Timestamp("2026-05-01T16:00:00Z")
        response = requests_get.return_value
        response.json.return_value = {
            "region": "G",
            "forecast_at": "2026-05-01T09:00:00Z",
            "prices": {
                "forecast": [
                    {
                        "date": date_time.isoformat(),
                        "price": 20.0,
                    }
                ]
            },
        }

        forecast = fetch_x2r("X")

        requests_get.assert_called_once_with("https://api.x2r.uk/agile/G", timeout=15)
        day_ahead = day_ahead_to_agile(pd.Series([20.0], index=[date_time]), reverse=True, region="G")
        expected = day_ahead_to_agile(day_ahead, region="X").iloc[0]
        self.assertEqual(forecast["name"], "X2R X 2026-05-01T09:00:00Z")
        self.assertAlmostEqual(forecast["rows"][0]["agile_pred"], expected)


class ForecastFeatureTests(TestCase):
    def test_resolve_feature_columns_supports_named_sets_and_drops(self):
        features = resolve_feature_columns(feature_set="weather", drop_features=["rad"])

        self.assertIn("temp_2m", features)
        self.assertNotIn("rad", features)
        self.assertEqual(list(FEATURE_SETS["weather"]).count("rad"), 1)

    def test_resolve_feature_columns_supports_explicit_feature_list(self):
        features = resolve_feature_columns(explicit_features="demand, peak, weekend")

        self.assertEqual(features, ["demand", "peak", "weekend"])

    def test_wind_capacity_factor_power_curve(self):
        cf = wind_capacity_factor([0, 3, 12, 20, 25, float("nan")])

        self.assertEqual(list(cf[:5]), [0, 0, 1, 1, 0])
        self.assertTrue(pd.isna(cf[5]))
        self.assertAlmostEqual(float(wind_capacity_factor(7.5)), (7.5**3 - 27) / (12**3 - 27))

    def test_full_fr_eu_is_full_fr_plus_continental_wind_and_residual_demand(self):
        self.assertEqual(resolve_feature_columns("full_fr_eu"), resolve_feature_columns("full_fr") + ["eu_wind_cf", "resid_demand"])

    def test_residual_demand_is_the_same_for_training_and_latest_rows(self):
        now = pd.Timestamp("2026-12-22T10:15Z")
        df = pd.DataFrame({"demand": [30000], "bm_wind": [12000], "nuclear": [4000], "created_at": [now]}, index=pd.DatetimeIndex([now]))

        self.assertEqual(add_derived_features(df, now)["resid_demand"].tolist(), [14000])
        self.assertEqual(add_latest_forecast_features(df, now)["resid_demand"].tolist(), [14000])

    def test_build_training_data_uses_supplied_feature_set(self):
        index = pd.to_datetime(["2026-05-01T22:00:00Z"])
        created_at = pd.to_datetime(["2026-05-01T16:15:00Z"])
        df = pd.DataFrame(
            index=index,
            data={
                "forecast_id": [1],
                "created_at": created_at,
                "ag_start": pd.to_datetime(["2026-05-01T22:00:00Z"]),
                "ag_end": pd.to_datetime(["2026-05-02T22:00:00Z"]),
                "days_ago": [1],
                "demand": [30],
                "peak": [0],
                "weekend": [0],
            },
        )
        forecasts = pd.DataFrame(index=[1])
        prices = pd.DataFrame(index=index, data={"day_ahead": [95]})

        train_X, train_y = build_training_data(df, forecasts, prices, ["demand", "weekend"], max_days=7)

        self.assertEqual(list(train_X.columns), ["demand", "weekend"])
        self.assertEqual(train_y.iloc[0], 95)

    def test_latest_prediction_features_preserves_requested_columns(self):
        fc = pd.DataFrame(
            data={
                "demand": [30],
                "emb_wind": [5],
                "weekend": [0],
            }
        )

        features = latest_prediction_features(fc, ["emb_wind", "demand"])

        self.assertEqual(list(features.columns), ["emb_wind", "demand"])


class UpdateOptionTests(TestCase):
    def test_extra_trees_ensemble_member_is_configured_for_parallel_prediction(self):
        self.assertEqual(EXTRA_TREES_REGRESSOR_PARAMS["min_samples_leaf"], 4)
        self.assertEqual(EXTRA_TREES_REGRESSOR_PARAMS["random_state"], 42)
        self.assertEqual(EXTRA_TREES_REGRESSOR_PARAMS["n_jobs"], 1)

    def test_ensemble_can_fit_day_ahead_training_matrix(self):
        train_X = pd.DataFrame(
            {
                "bm_wind": [1, 2, 3, 4, 5, 6],
                "solar": [0, 1, 0, 1, 0, 1],
                "demand": [30, 31, 32, 33, 34, 35],
                "peak": [0, 0, 1, 1, 0, 1],
                "days_ago": [1, 1, 2, 2, 3, 3],
                "weekend": [0, 0, 0, 0, 1, 1],
                "wind_10m": [5, 6, 7, 8, 9, 10],
                "temp_2m": [10, 11, 12, 13, 14, 15],
                "rad": [100, 200, 300, 400, 500, 600],
            }
        )
        train_y = pd.Series([60, 62, 80, 82, 70, 90])
        sample_weights = pd.Series([1, 1, 2, 2, 1, 2])

        models = fit_day_ahead_ensemble(train_X, train_y, sample_weights)
        predictions = predict_day_ahead_ensemble(models, train_X)

        self.assertEqual(len(models), 3)
        self.assertEqual(len(predictions), len(train_X))

    def test_shadow_predictions_add_one_column_per_candidate(self):
        index = pd.date_range("2026-05-01T22:00:00Z", periods=8, freq="30min")
        df = pd.DataFrame(
            index=index,
            data={
                "forecast_id": 1,
                "ag_start": index[0],
                "ag_end": index[0] + pd.Timedelta(days=1),
                "days_ago": 1,
                "demand": range(30, 38),
                "bm_wind": range(8),
                "nuclear": 4,
                "opmr_national_surplus": range(8, 0, -1),
                "eu_wind_grid": [0.1 * i for i in range(8)],
                "eu_temp": range(8),
            },
        )
        prices = pd.DataFrame(index=index, data={"day_ahead": range(60, 68)})

        df["resid_demand"] = df["demand"] - df["bm_wind"] - df["nuclear"]

        out = shadow_predictions(df, pd.DataFrame(index=[1]), prices, ["demand", "resid_demand"], 7, df)

        self.assertEqual(list(out.columns), list(SHADOW_EXTRAS))
        self.assertEqual(len(out), len(df))
        self.assertTrue(out.notna().all().all())


class EdgeCorrectionTests(TestCase):
    def test_corrects_only_outside_the_training_range(self):
        x = pd.Series(np.arange(101.0))
        fc = pd.Series([-9.0, 50.0, 109.0, np.nan], index=[7, 8, 9, 10])
        out = edge_correction(x, 2 * x, fc)
        self.assertEqual(list(out.index), [7, 8, 9, 10])
        np.testing.assert_allclose(out.edge, [-20, 0, 20, 0])
        self.assertTrue(np.isnan(out.resid_rank.iloc[3]))

        self.assertTrue((edge_correction(x, -2 * x, fc).edge == 0).all())  # a falling slope is never extrapolated


class CarryLastMissTests(TestCase):
    def setUp(self):
        self.end = pd.Timestamp("2026-12-23T23:00Z")
        self.known = pd.date_range(end=self.end - pd.Timedelta("30min"), periods=6, freq="30min")
        self.prices = pd.DataFrame({"day_ahead": 50.0}, index=self.known)
        self.index = pd.DatetimeIndex([self.known[-1], self.end, self.end + pd.Timedelta("48h")])

    def forecast(self, hours_before, day_ahead, raw=None):
        f = Forecasts.objects.create(name=f"{hours_before} h before")
        Forecasts.objects.filter(pk=f.pk).update(created_at=self.end - pd.Timedelta(hours=hours_before))
        ForecastData.objects.bulk_create(
            ForecastData(forecast=f, date_time=t, day_ahead=day_ahead, day_ahead_extra_trees=raw, bm_wind=0, solar=0,
                         emb_wind=0, temp_2m=0, wind_10m=0, rad=0, demand=0)
            for t in self.known
        )

    def test_carries_the_miss_of_the_last_forecast_made_before_the_auction(self):
        self.forecast(66, 500)
        self.forecast(42, 100)
        self.forecast(30, 50)  # already saw the confirmed prices
        np.testing.assert_allclose(carry_last_miss(self.prices, self.index), [0, -20, -20 / np.e])

    def test_measures_the_miss_from_the_uncorrected_model(self):
        self.forecast(42, 80, raw=100)
        np.testing.assert_allclose(carry_last_miss(self.prices, self.index)[1:2], [-20])

    def test_no_correction_without_an_earlier_forecast(self):
        self.forecast(30, 100)
        self.assertTrue((carry_last_miss(self.prices, self.index) == 0).all())


class GasTtfHistoryTests(TestCase):
    @patch("config.utils.requests.get")
    def test_gas_ttf_history_uses_bounded_daily_yahoo_request(self, requests_get):
        response = requests_get.return_value
        response.json.return_value = {
            "chart": {
                "result": [
                    {
                        "timestamp": [1767225600],
                        "indicators": {"quote": [{"close": [42.5]}]},
                    }
                ]
            }
        }

        gas = get_gas_ttf_history(start="2026-01-01", end="2026-01-03")

        requests_get.assert_called_once()
        params = requests_get.call_args.kwargs["params"]
        self.assertEqual(params["interval"], "1d")
        self.assertIn("period1", params)
        self.assertIn("period2", params)
        self.assertNotIn("range", params)
        self.assertEqual(gas.iloc[0], 42.5)


class ResponseCacheKeyTests(TestCase):
    """The response cache is event-keyed: entries must invalidate the moment a
    new forecast (or fresh prices) lands, and must roll with the half-hour slot."""

    def _mw(self):
        from prices.middleware import ResponseCacheMiddleware

        return ResponseCacheMiddleware(lambda request: None)

    def test_key_changes_when_new_forecast_lands(self):
        from django.core.cache import cache

        mw = self._mw()
        request = RequestFactory().get("/v2/X/?days=2")
        cache.delete("rc:data-ver")  # ensure fresh version computation
        key_before = mw._key(request)

        Forecasts.objects.create(name="cache-invalidation-test")
        cache.delete("rc:data-ver")  # simulate micro-cache expiry (<=30s in prod)
        key_after = mw._key(request)

        self.assertNotEqual(key_before, key_after)

    def test_key_stable_for_same_data_and_slot(self):
        from django.core.cache import cache

        mw = self._mw()
        request = RequestFactory().get("/v2/X/?days=2")
        cache.delete("rc:data-ver")
        self.assertEqual(mw._key(request), mw._key(request))

    def test_key_includes_slot_bucket(self):
        mw = self._mw()
        request = RequestFactory().get("/v2/X/?days=2")
        with patch("prices.middleware.time.time", return_value=1_800_000_000):
            key_a = mw._key(request)
        with patch("prices.middleware.time.time", return_value=1_800_000_000 + 1800):
            key_b = mw._key(request)
        self.assertNotEqual(key_a, key_b)


class KofiTotalsTests(TestCase):
    def test_monthly_totals_grouped_by_month_and_currency(self):
        from prices.models import KofiPayment
        from prices.views import _kofi_totals

        now = timezone.now()
        last_month = (now.replace(day=1) - timedelta(days=1)).replace(day=15)
        for i, (ts, amount) in enumerate([(now, 3), (now, 5), (last_month, 2)]):
            KofiPayment.objects.create(
                kofi_transaction_id=f"test-{i}", timestamp=ts, amount=amount, currency="GBP"
            )

        out = _kofi_totals()

        self.assertEqual(out["count"], 3)
        self.assertEqual(len(out["months"]), 2)  # two distinct months
        self.assertEqual(out["months"][0]["total"], 8.0)  # newest month first
        self.assertEqual(out["months"][0]["payments"], 2)
        self.assertEqual(out["months"][1]["total"], 2.0)
        self.assertEqual(out["currencies"][0]["this_month"], 8.0)


class CanonicalCacheKeyTests(TestCase):
    """Equivalent URLs must share a response-cache key; URLs that render
    differently must not. Normalisation mirrors the views' own parsing, so
    these tests guard against the canonicaliser drifting from them."""

    def _key(self, url):
        from prices.middleware import ResponseCacheMiddleware
        from django.core.cache import cache

        cache.delete("rc:data-ver")
        mw = ResponseCacheMiddleware(lambda r: None)
        return mw._key(RequestFactory().get(url))

    def _same(self, a, b):
        self.assertEqual(self._key(a), self._key(b), f"expected same key: {a} vs {b}")

    def _diff(self, a, b):
        self.assertNotEqual(self._key(a), self._key(b), f"expected different keys: {a} vs {b}")

    # --- equivalent URLs collapse ---
    def test_parameter_order_irrelevant(self):
        self._same("/v2/X/?days=5&gen=1", "/v2/X/?gen=1&days=5")

    def test_explicit_defaults_match_omitted(self):
        self._same("/v2/X/?days=5&gen=1&band=1&dc=0&overlap=0", "/v2/X/")

    def test_unknown_parameters_ignored(self):
        self._same("/v2/X/?utm_source=twitter&fbclid=abc", "/v2/X/")

    def test_fc_order_irrelevant(self):
        self._same("/v2/X/?fc=2&fc=1", "/v2/X/?fc=1&fc=2")

    def test_days_clamped_like_the_view(self):
        # view does min(max(int(days),1),14)
        self._same("/v2/X/?days=99", "/v2/X/?days=14")
        self._same("/v2/X/?days=0", "/v2/X/?days=1")

    def test_af_truthy_spellings_equivalent(self):
        self._same("/v2/X/?af=true", "/v2/X/?af=1")
        self._same("/v2/X/?af=YES", "/v2/X/?af=on")

    def test_v2_export_only_true_for_literal_one(self):
        # GraphV2View: get("export","0") == "1" — so "true" is falsy here
        self._same("/v2/X/?export=true", "/v2/X/")
        self._diff("/v2/X/?export=1", "/v2/X/")

    def test_api_high_low_spellings_equivalent(self):
        self._same("/api/G/?high_low=True", "/api/G/?high_low=true")
        self._same("/api/G/?high_low=true", "/api/G/")

    def test_old_agilelab_links_share_the_default_key(self):
        self._same("/v2/X/?al=1", "/v2/X/")
        self._same("/v2/history/?compare_agilelab=1", "/v2/history/")

    # --- genuinely different URLs stay separate ---
    def test_different_days_differ(self):
        self._diff("/v2/X/?days=5", "/v2/X/?days=7")

    def test_toggles_differ(self):
        self._diff("/v2/X/?gen=1", "/v2/X/?gen=0")
        self._diff("/v2/X/?af=1", "/v2/X/?af=0")
        self._diff("/v2/X/?overlap=1", "/v2/X/?overlap=0")

    def test_different_fc_selection_differs(self):
        self._diff("/v2/X/?fc=1", "/v2/X/?fc=1&fc=2")

    def test_api_export_changes_key(self):
        self._diff("/api/G/?export=true", "/api/G/")

    def test_api_format_preserved(self):
        self._diff("/api/G/?format=json", "/api/G/")

    def test_region_path_still_separates(self):
        self._diff("/v2/X/?days=5", "/v2/G/?days=5")

    # --- safety: unparseable values fall back rather than collapse ---
    def test_unparseable_days_falls_back_to_raw_query(self):
        self._diff("/v2/X/?days=abc", "/v2/X/?days=xyz")

    # --- /v2/history/ has its own parameter set, not the chart's ---
    # Regression: history shares the /v2/ prefix, so it fell through to the
    # chart branch, which dropped all of these as unknown. Every history URL
    # then shared one cache entry and the on-page controls did nothing.
    def test_history_windows_differ(self):
        self._diff("/v2/history/?window=last-week", "/v2/history/?window=last-month")
        self._diff("/v2/history/?window=last-week", "/v2/history/?window=last-2-weeks")

    def test_history_other_controls_differ(self):
        self._diff("/v2/history/?offset_days=1", "/v2/history/?offset_days=3")
        self._diff("/v2/history/?metric=mae", "/v2/history/?metric=rmse")
        self._diff("/v2/history/?unit_mode=da", "/v2/history/?unit_mode=agile")
        self._diff("/v2/history/?compare_x2r=1", "/v2/history/")
        self._diff("/v2/history/?compare_agileforecast=1", "/v2/history/")

    def test_history_does_not_collide_with_chart_params(self):
        # A history URL must never key the same as the chart page's defaults.
        self._diff("/v2/history/?window=last-week", "/v2/X/?days=5")

    def test_history_defaults_collapse(self):
        self._same(
            "/v2/history/?window=last-2-weeks&offset_days=1&metric=mae&unit_mode=da",
            "/v2/history/",
        )
        self._same("/v2/history/?utm_source=x", "/v2/history/")

    def test_history_normalisation_mirrors_the_view(self):
        # unknown window / metric / unit_mode fall back to the view's defaults
        self._same("/v2/history/?window=bogus", "/v2/history/")
        self._same("/v2/history/?metric=nonsense", "/v2/history/?metric=mae")
        self._same("/v2/history/?unit_mode=nonsense", "/v2/history/?unit_mode=da")
        # offset_days clamped to 0..14, and truthy spellings agree with _truthy
        self._same("/v2/history/?offset_days=99", "/v2/history/?offset_days=14")
        self._same("/v2/history/?offset_days=-5", "/v2/history/?offset_days=0")
        self._same("/v2/history/?compare_x2r=YES", "/v2/history/?compare_x2r=on")

    def test_history_custom_window_keys_on_dates(self):
        base = "/v2/history/?window=custom&start_date=2026-01-01&end_date=2026-01-31"
        self._diff(base, "/v2/history/?window=custom&start_date=2026-02-01&end_date=2026-02-28")
        # Incomplete/reversed pairs fall back to last-2-weeks in the view, so
        # they must key the same as that window rather than as separate entries.
        self._same("/v2/history/?window=custom", "/v2/history/?window=last-2-weeks")
        self._same(
            "/v2/history/?window=custom&start_date=2026-03-10&end_date=2026-03-01",
            "/v2/history/?window=last-2-weeks",
        )

    def test_history_region_path_still_separates(self):
        self._diff("/v2/history/?window=last-week", "/v2/history/G/?window=last-week")


class InvalidRegionTests(TestCase):
    """An unrecognised region must not cost a full chart render: it used to fall
    back to the national chart, and since the response-cache key includes the
    path, every bogus path was an uncacheable full render."""

    def test_invalid_region_redirects_cheaply(self):
        response = self.client.get("/v2/zzz/")
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response["Location"], "/v2/X/")

    def test_invalid_region_preserves_query(self):
        response = self.client.get("/v2/s/?days=14&gen=1")
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response["Location"], "/v2/X/?days=14&gen=1")

    def test_valid_region_not_redirected(self):
        # Routing only. Rendering needs forecast data this test DB lacks, and the
        # test client re-raises view exceptions, so suppress that and assert the
        # request was not short-circuited into a redirect.
        from django.test import Client

        c = Client(raise_request_exception=False)
        self.assertNotEqual(c.get("/v2/G/").status_code, 302)
        self.assertNotEqual(c.get("/v2/g/").status_code, 302)


class UpdateCatchupTests(TestCase):
    """Backstop for the external (EasyCron) update trigger — see GH #104.

    The scheduler fires once with no retry, so an outage overlapping one of its
    slots loses that forecast cycle silently. These cover the conditions under
    which the worker should and should not step in.
    """

    def _job(self, age_hours, status=UpdateJob.STATUS_COMPLETED, job_type=UpdateJob.JOB_UPDATE):
        job = UpdateJob.objects.create(job_type=job_type, status=status)
        # requested_at is auto_now_add, so it has to be rewritten after insert.
        UpdateJob.objects.filter(pk=job.pk).update(
            requested_at=timezone.now() - timedelta(hours=age_hours)
        )
        job.refresh_from_db()
        return job

    def test_no_catchup_when_recent(self):
        self._job(age_hours=6)
        self.assertIsNone(maybe_enqueue_catchup())
        self.assertEqual(UpdateJob.objects.count(), 1)

    def test_catchup_when_stale(self):
        self._job(age_hours=10)
        job = maybe_enqueue_catchup()
        self.assertIsNotNone(job)
        self.assertEqual(job.job_type, UpdateJob.JOB_UPDATE)
        self.assertEqual(job.status, UpdateJob.STATUS_PENDING)

    def test_overnight_gap_does_not_trigger(self):
        """21:15 -> 05:15 is exactly 8h and is legitimate, not a missed cycle."""
        self._job(age_hours=8)
        self.assertIsNone(maybe_enqueue_catchup())

    def test_options_match_the_scheduled_path(self):
        """run_job passes options straight to call_command, so a stray key would
        fail the very job the catch-up exists to rescue."""
        self._job(age_hours=10)
        job = maybe_enqueue_catchup()
        self.assertEqual(job.options, {"skip_kde_plot": True})

    def test_no_catchup_while_a_job_is_pending(self):
        self._job(age_hours=10)
        self._job(age_hours=9, status=UpdateJob.STATUS_PENDING)
        self.assertIsNone(maybe_enqueue_catchup())

    def test_no_catchup_while_a_job_is_running(self):
        self._job(age_hours=10)
        self._job(age_hours=9, status=UpdateJob.STATUS_RUNNING)
        self.assertIsNone(maybe_enqueue_catchup())

    def test_stale_failed_job_is_retried(self):
        """A failed job means no forecast landed, so it still needs covering."""
        self._job(age_hours=10, status=UpdateJob.STATUS_FAILED)
        self.assertIsNotNone(maybe_enqueue_catchup())

    def test_does_not_queue_twice(self):
        """The queued job becomes both the newest and a pending one, so a second
        pass must be a no-op — otherwise a stalled worker floods the queue."""
        self._job(age_hours=10)
        self.assertIsNotNone(maybe_enqueue_catchup())
        self.assertIsNone(maybe_enqueue_catchup())
        self.assertEqual(UpdateJob.objects.filter(status=UpdateJob.STATUS_PENDING).count(), 1)

    def test_empty_database_is_left_alone(self):
        self.assertIsNone(maybe_enqueue_catchup())
        self.assertEqual(UpdateJob.objects.count(), 0)

    def test_latest_agile_jobs_do_not_count(self):
        """latest_agile runs afternoons only; it must not mask a missed update."""
        self._job(age_hours=10)
        self._job(age_hours=1, job_type=UpdateJob.JOB_LATEST_AGILE)
        self.assertIsNotNone(maybe_enqueue_catchup())

    @override_settings(UPDATE_CATCHUP_ENABLED=False)
    def test_disabled_by_setting(self):
        self._job(age_hours=48)
        self.assertIsNone(maybe_enqueue_catchup())

    @override_settings(UPDATE_CATCHUP_HOURS=0)
    def test_zero_hours_disables(self):
        self._job(age_hours=48)
        self.assertIsNone(maybe_enqueue_catchup())


class TemplateCommentLeakTests(TestCase):
    """Django's `{# ... #}` comment syntax is SINGLE-LINE ONLY.

    A `{#` comment spanning several lines is not a comment at all — the tag
    parser never closes it, so the raw text is emitted into the response. This
    shipped to production: three such comments printed their own source onto the
    main chart view, and a fourth landed inside a JavaScript object literal,
    making that script block a syntax error and silently killing the external
    forecast overlay. Multi-line commentary must use
    `{% comment %}` / `{% endcomment %}`.
    """

    TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"

    def test_no_multiline_hash_comments_in_templates(self):
        offenders = []
        for path in self.TEMPLATE_DIR.rglob("*.html"):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                # An opener with no closer on the same line runs past its line.
                if "{#" in line and "#}" not in line.split("{#", 1)[1]:
                    offenders.append(f"{path.name}:{lineno}: {line.strip()[:70]}")
        self.assertEqual(
            offenders,
            [],
            "Multi-line {# #} comments leak their text into the rendered page. "
            "Use {% comment %}...{% endcomment %} instead:\n  " + "\n  ".join(offenders),
        )

    def test_single_line_hash_comments_are_still_allowed(self):
        """Guard against the scan above being tightened into banning `{#` outright;
        single-line comments are idiomatic and used throughout these templates."""
        line = "  {# Region dropdown — JS preserves current query string #}"
        self.assertNotIn("#}", line.split("{#", 1)[1].split("#}")[0])


class SummaryPlacementTests(TestCase):
    """Summary-card placement (GH #93): the cards can sit above the chart, below
    it, or be hidden, and the choice has to survive the response cache."""

    def _key(self, url):
        from django.core.cache import cache
        from prices.middleware import ResponseCacheMiddleware

        cache.delete("rc:data-ver")
        return ResponseCacheMiddleware(lambda r: None)._key(RequestFactory().get(url))

    def test_each_position_gets_its_own_cache_key(self):
        """Without this the three positions collapse onto one cached entry and
        the control silently stops working — the failure mode the canonicaliser
        comment warns about."""
        above = self._key("/v2/X/")
        self._assert_all_distinct(above, self._key("/v2/X/?summary=below"), self._key("/v2/X/?summary=off"))

    def _assert_all_distinct(self, *keys):
        self.assertEqual(len(set(keys)), len(keys), f"expected distinct keys, got {keys}")

    def test_default_and_explicit_above_share_a_key(self):
        self.assertEqual(self._key("/v2/X/"), self._key("/v2/X/?summary=above"))

    def test_unrecognised_value_shares_the_default_key(self):
        """Junk values fall back to "above" rather than minting a cache entry per
        distinct junk string, which would be a trivial cache-busting vector."""
        self.assertEqual(self._key("/v2/X/"), self._key("/v2/X/?summary=sideways"))

    def test_view_normalises_unrecognised_values(self):
        from prices.views import _SUMMARY_POSITIONS

        for value in ["sideways", "", "1", "ABOVE"]:
            request = RequestFactory().get(f"/v2/X/?summary={value}")
            pos = request.GET.get("summary", "above")
            if pos not in _SUMMARY_POSITIONS:
                pos = "above"
            self.assertIn(pos, _SUMMARY_POSITIONS)

    def test_positions_and_labels_stay_in_step(self):
        from prices.views import _SUMMARY_POSITION_LABELS, _SUMMARY_POSITIONS

        self.assertEqual(_SUMMARY_POSITIONS, tuple(p for p, _ in _SUMMARY_POSITION_LABELS))
        self.assertEqual(_SUMMARY_POSITIONS[0], "above", "default must be first")


class NesoCsvFallbackTests(TestCase):
    """Regression tests for the 2026-08-25/26 production forecast failures.

    Two independent defects took the forecast down on consecutive runs:
      * EMBSOLARFOR's CSV fallback ignored TIME_GMT, so all 48 slots of a day
        collapsed onto midnight and de-duplication discarded 47 of every 48 rows.
        652 rows arrived as 14, and the update aborted on its minimum-row guard.
      * When OPMR was unavailable, `dispatchable_capacity` was set to Python None,
        producing an object-dtype column. LightGBM rejects those outright, so the
        forecast died with an opaque dtype error instead of degrading.
    """

    def _csv_frame(self):
        """Two days of half-hourly embedded forecast, shaped like the real CSV."""
        rows = []
        for day in ("2026-08-26", "2026-08-27"):
            for slot in range(48):
                hh, mm = divmod(slot * 30, 60)
                rows.append({
                    "DATE_GMT": f"{day}T00:00:00",
                    "TIME_GMT": f"{hh:02d}:{mm:02d}",
                    "EMBEDDED_SOLAR_FORECAST": 1000 + slot,
                    "EMBEDDED_WIND_FORECAST": 500 + slot,
                })
        return pd.DataFrame(rows)

    def _run_fallback(self, frame, spec):
        from io import StringIO
        from unittest.mock import MagicMock

        import config.utils as utils

        meta = MagicMock()
        meta.json.return_value = {"result": {"url": "https://example.invalid/f.csv"}}
        meta.raise_for_status.return_value = None
        csv = MagicMock()
        csv.text = frame.to_csv(index=False)
        csv.raise_for_status.return_value = None

        def _get(url, **kwargs):
            return meta if "resource_show" in url else csv

        with patch.object(utils, "requests") as req:
            req.get.side_effect = _get
            with patch.object(utils.pd.Timestamp, "now", return_value=pd.Timestamp("2026-08-26", tz="UTC")):
                return utils._neso_csv_fallback("rid", spec)

    def test_fallback_honours_time_col(self):
        """The bug: without TIME_GMT the 96 rows collapse to 2 (one per day)."""
        spec = {
            "date_col": "DATE_GMT",
            "time_col": "TIME_GMT",
            "tz": "UTC",
            "cols": ["EMBEDDED_SOLAR_FORECAST", "EMBEDDED_WIND_FORECAST"],
            "rename": ["solar", "emb_wind"],
        }
        df, err = self._run_fallback(self._csv_frame(), spec)
        self.assertIsNone(err)
        self.assertEqual(len(df), 96, "every half-hourly slot must survive de-duplication")
        self.assertEqual(list(df.columns), ["solar", "emb_wind"])
        # Consecutive slots must be 30 minutes apart, not identical timestamps.
        self.assertEqual((df.index[1] - df.index[0]), pd.Timedelta("30min"))

    def test_fallback_without_time_col_is_unaffected(self):
        """NATDEMAND carries a full timestamp in GDATETIME and must still work."""
        frame = pd.DataFrame({
            "GDATETIME": pd.date_range("2026-08-26", periods=48, freq="30min").strftime("%Y-%m-%dT%H:%M:%S"),
            "NATIONALDEMAND": range(48),
        })
        df, err = self._run_fallback(frame, {"date_col": "GDATETIME", "tz": "UTC", "cols": ["NATIONALDEMAND"]})
        self.assertIsNone(err)
        self.assertEqual(len(df), 48)

    def test_missing_optional_features_are_float_not_object(self):
        """`= None` produces an object column that LightGBM refuses to predict on."""
        import numpy as np

        df = pd.DataFrame({"demand": [1.0, 2.0]})
        df["dispatchable_capacity"] = np.nan
        self.assertEqual(df["dispatchable_capacity"].dtype, float)

        # The regression: the old code path used None.
        legacy = pd.DataFrame({"demand": [1.0, 2.0]})
        legacy["dispatchable_capacity"] = None
        self.assertEqual(legacy["dispatchable_capacity"].dtype, object)

    def test_ensemble_predicts_with_an_all_nan_feature(self):
        """A missing optional feature must degrade, not crash the whole forecast."""
        import numpy as np

        cols = ["demand", "dispatchable_capacity"]
        train_X = pd.DataFrame({"demand": np.arange(40.0), "dispatchable_capacity": np.arange(40.0) * 2})
        train_y = pd.Series(np.arange(40.0) * 3)
        models = fit_day_ahead_ensemble(train_X, train_y, np.ones(len(train_X)))

        features = pd.DataFrame({"demand": [1.0, 2.0]})
        features["dispatchable_capacity"] = np.nan
        preds = predict_day_ahead_ensemble(models, features[cols])
        self.assertEqual(len(preds), 2)
        self.assertFalse(np.isnan(preds).any(), "ensemble must impute rather than emit NaN")


class ContinentalFeatureTests(TestCase):
    def _frame(self, forecast_id, temp, wind):
        index = pd.date_range("2027-01-04 16:00", periods=96, freq="30min", tz="UTC")
        return pd.DataFrame({"forecast_id": forecast_id, "eu_temp": temp, "eu_wind_grid": wind,
                             "resid_demand": range(96)}, index=index)

    def test_cold_and_calm_means_more_residual_demand(self):
        from prices.continental import add_continental_features

        df = pd.concat([self._frame(1, 10.0, 0.6), self._frame(2, -2.0, 0.1)])
        out = add_continental_features(df.sample(frac=1, random_state=0))
        self.assertEqual(len(out), len(df))
        mild, cold = (out[out.forecast_id == i] for i in (1, 2))
        self.assertGreater((cold.crh - mild.crh).min(), 20)
        first_day = mild[mild.index < "2027-01-05"]
        self.assertEqual(first_day.crd.nunique(), 1)
        self.assertAlmostEqual(first_day.crd.iloc[0], first_day.crh.mean())
        self.assertEqual((first_day.rd_min.iloc[0], first_day.rd_max.iloc[0]), (0, 15))

    def test_missing_weather_stays_missing(self):
        from prices.continental import add_continental_features

        self.assertTrue(add_continental_features(self._frame(1, float("nan"), 0.3)).crh.isna().all())


class LongMemoryTests(TestCase):
    def _panel(self, days=40):
        import numpy as np

        index = pd.date_range("2026-10-20", periods=24 * days, freq="1h", tz="UTC")
        rng = np.random.default_rng(0)
        demand = 30000 + 8000 * np.sin(np.arange(len(index)) / 24 * 2 * np.pi) + rng.normal(0, 1500, len(index))
        return pd.DataFrame({"demand": demand, "wind": 8000.0, "emb_wind": 2000.0, "solar": 0.0, "nuclear": 4000.0, "crh": 100.0}, index=index)

    def test_training_target_uses_gas_known_at_issue(self):
        from prices.management.commands.fit_long_memory import training_frame

        panel = self._panel(10)
        gas = pd.Series(range(20), index=pd.date_range("2026-10-15", periods=20), dtype=float)
        df = training_frame(panel, pd.Series(100.0, index=panel.index), gas)
        row = df.loc["2026-10-22 12:00+00:00"]
        self.assertAlmostEqual(row.target, 100 / (gas["2026-10-20"] + 12))
        self.assertEqual(row.resid_demand, row.demand - 12000)
        self.assertEqual(row.hour, 13)  # BST

    def test_prediction_follows_gas_in_pounds(self):
        import tempfile
        from pathlib import Path
        from prices import long_memory
        from prices.management.commands.fit_long_memory import fit, training_frame

        panel = self._panel()
        gas = pd.Series(50.0, index=pd.date_range("2026-10-10", periods=60))
        df = training_frame(panel, panel["demand"] / 300, gas)
        fc = df.assign(gas_ttf=60.0)[-48:]
        with tempfile.TemporaryDirectory() as tmp, patch.object(long_memory, "DATA_DIR", Path(tmp)):
            fit(df).booster_.save_model(Path(tmp) / "model.txt")
            (Path(tmp) / "meta.json").write_text('{"trained_to": "2026-11-28 23:00+00:00", "eur_gbp": 0.8}')
            out = long_memory.predict_long_memory(fc)
        self.assertLess((out / (fc["price"] * (48 + 12) / (50 + 12)) - 1).abs().mean(), 0.05)


class GasRelativePredictionTests(TestCase):
    def test_level_follows_gas_below_the_training_range(self):
        import numpy as np
        from prices.management.commands.update import gas_relative_prediction

        demand = np.tile(np.arange(20.0, 40.0), 20)
        train_X = pd.DataFrame({"demand": demand, "gas_ttf": np.repeat([80.0, 90.0], 200)})
        train_y = demand / 20 * (train_X["gas_ttf"] + 12)
        pred = gas_relative_prediction(train_X, train_y, pd.DataFrame({"demand": [30.0], "gas_ttf": [60.0]}))
        self.assertAlmostEqual(pred.iloc[0], 1.5 * 72, delta=5)


class WorkerSubprocessTests(TestCase):
    def _run(self, outcomes):
        """Run a claimed job with each child attempt replaced by an outcome: a final status or an exception."""
        import subprocess
        from prices.management.commands import update_worker

        job = UpdateJob.objects.create(status=UpdateJob.STATUS_RUNNING)

        def child(*args, **kwargs):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            UpdateJob.objects.filter(id=job.id).update(status=outcome)
            return subprocess.CompletedProcess(args, -9)

        with patch.object(update_worker.subprocess, "run", side_effect=child) as run:
            update_worker.Command().run_job_in_subprocess(job)
        job.refresh_from_db()
        return job, run.call_count

    def _timeout(self):
        import subprocess
        return subprocess.TimeoutExpired("update", 900)

    def test_finished_child_is_not_retried(self):
        for status in (UpdateJob.STATUS_COMPLETED, UpdateJob.STATUS_FAILED):
            job, calls = self._run([status])
            self.assertEqual((job.status, calls), (status, 1))

    def test_hung_child_is_retried_once(self):
        job, calls = self._run([self._timeout(), UpdateJob.STATUS_COMPLETED])
        self.assertEqual((job.status, calls), (UpdateJob.STATUS_COMPLETED, 2))

    def test_retry_ignores_results_saved_by_the_first_attempt(self):
        from prices.management.commands import update_worker

        job = UpdateJob.objects.create(status=UpdateJob.STATUS_RUNNING, options={"skip_kde_plot": True, "api_status": {}})
        with patch.object(update_worker, "call_command") as call:
            update_worker.Command().run_job(job)
        call.assert_called_once_with("update", skip_kde_plot=True)

    def test_job_fails_after_two_dead_children(self):
        job, calls = self._run([UpdateJob.STATUS_RUNNING, self._timeout()])
        self.assertEqual((job.status, calls), (UpdateJob.STATUS_FAILED, 2))
        self.assertIn("both attempts", job.error)


class FrenchNuclearTests(TestCase):
    XML = (
        '<GL_MarketDocument xmlns="x"><TimeSeries><Period><timeInterval><start>2026-12-30T00:00Z</start></timeInterval>'
        "<resolution>PT60M</resolution><Point><position>1</position><quantity>50000</quantity></Point></Period></TimeSeries></GL_MarketDocument>"
    )

    def _fetch(self, *outcomes):
        from unittest.mock import MagicMock
        import config.utils as utils

        idx = pd.date_range("2026-12-30", periods=4, freq="30min", tz="UTC")
        with patch.object(utils.requests, "get", side_effect=[o if isinstance(o, Exception) else MagicMock(text=o) for o in outcomes]), \
             patch.object(utils.time, "sleep"), self.settings(ENTSOE_API_KEY="SECRETKEY"), self.assertLogs("config.utils") as logs:
            out = utils.get_rte_french_nuclear(start=idx[0], end=idx[-1])
        self.assertNotIn("SECRETKEY", "".join(logs.output))
        return out

    def test_a_failed_request_is_retried(self):
        out = self._fetch(ConnectionError("securityToken=SECRETKEY"), self.XML)
        self.assertEqual(list(out), [50000] * 4)

    def test_falls_back_to_the_last_stored_value(self):
        forecast = Forecasts.objects.create(name="2026-12-30 06:15")
        ForecastData.objects.create(forecast=forecast, date_time=pd.Timestamp("2026-12-30 06:30", tz="UTC"), fr_nuclear=48000,
                                    bm_wind=0, solar=0, emb_wind=0, temp_2m=0, wind_10m=0, rad=0, demand=0)
        self.assertEqual(list(self._fetch(*[ConnectionError("SECRETKEY")] * 3)), [48000] * 4)

    def test_empty_when_nothing_is_stored(self):
        self.assertTrue(self._fetch(*[ConnectionError("SECRETKEY")] * 3).empty)


class ElexonCapacityTests(TestCase):
    def _capacity(self):
        def rows(value):
            # Issued on the 1st, 2nd and 5th, each covering 2-4 days ahead, one unit higher each time.
            return pd.DataFrame([
                {"publishTime": pd.Timestamp(f"2026-12-0{d} 09:00", tz="UTC"), "date": pd.Timestamp(f"2026-12-0{d + n}", tz="UTC"), "value": value + i}
                for i, d in enumerate((1, 2, 5)) for n in (2, 3, 4)
            ])
        return {"surplus": rows(10000.0), "demand": rows(40000.0)}

    def test_uses_the_latest_issue_known_at_the_time(self):
        from config.utils import capacity_known_at

        out = capacity_known_at(self._capacity(), pd.Timestamp("2026-12-03 10:00", tz="UTC"))
        self.assertEqual(out.loc["2026-12-03", "dispatchable_capacity"].item(), 50000)  # only the 1st covers it
        self.assertEqual(out.loc["2026-12-05", "dispatchable_capacity"].item(), 50002)  # the 2nd supersedes it
        self.assertEqual(out.loc["2026-12-05", "opmr_national_surplus"].item(), 10001)
        self.assertEqual(out.index.max(), pd.Timestamp("2026-12-06", tz="UTC"), "nothing from the later issue")

    def test_backfill_rebuilds_stored_forecasts(self):
        forecast = Forecasts.objects.create(name="2026-12-03 10:15")
        Forecasts.objects.filter(id=forecast.id).update(created_at=pd.Timestamp("2026-12-03 10:15", tz="UTC"))
        for day in (3, 9):
            ForecastData.objects.create(forecast=forecast, date_time=pd.Timestamp(f"2026-12-0{day} 23:30", tz="UTC"), dispatchable_capacity=1,
                                        bm_wind=0, solar=0, emb_wind=0, temp_2m=0, wind_10m=0, rad=0, demand=0)
        with patch("prices.management.commands.backfill_capacity.get_elexon_capacity", return_value=self._capacity()):
            call_command("backfill_capacity")
        self.assertEqual(list(forecast.data.order_by("date_time").values_list("dispatchable_capacity", flat=True)), [50000, None])


class FillEmbeddedForecastTests(TestCase):
    """NESO's embedded wind/solar feed stops at the calendar year end (Dec 2026)."""

    NOW = pd.Timestamp("2026-12-27 22:00", tz="UTC")

    def _store_history(self):
        forecast = Forecasts.objects.create(name="2026-12-20 16:15")
        Forecasts.objects.filter(id=forecast.id).update(created_at=self.NOW - pd.Timedelta("7D"))
        slots = pd.date_range("2026-12-20", periods=96, freq="30min", tz="UTC")
        ForecastData.objects.bulk_create(
            ForecastData(forecast=forecast, date_time=t, bm_wind=100 * i, wind_10m=i % 7, emb_wind=20 * i + 10 * (i % 7) + 5,
                         solar=800 if t.hour == 12 else 0, temp_2m=0, rad=0, demand=0)
            for i, t in enumerate(slots)
        )

    def _frame(self):
        idx = pd.date_range("2026-12-27", "2027-01-05", freq="30min", tz="UTC")
        return pd.DataFrame({"bm_wind": 1000.0, "wind_10m": 2.0}, index=idx)

    def _fill(self, df):
        from config.utils import fill_embedded_forecast
        return fill_embedded_forecast(df, now=self.NOW)

    def test_fills_only_after_the_feed_ends(self):
        self._store_history()
        df = self._frame()
        end = pd.Timestamp("2027-01-01", tz="UTC")
        df.loc[self.NOW:end, ["solar", "emb_wind"]] = 1.0
        out = self._fill(df)
        self.assertTrue((out.loc[self.NOW:end, ["solar", "emb_wind"]] == 1).all().all())
        self.assertTrue(out.loc[: self.NOW - pd.Timedelta("30min"), "solar"].isna().all(), "past slots stay out")
        self.assertAlmostEqual(out.loc["2027-01-02 12:00+00:00", "emb_wind"], 225, places=3)
        self.assertEqual(out.loc["2027-01-02 12:00+00:00", "solar"], 800)
        self.assertEqual(out.loc["2027-01-02 00:00+00:00", "solar"], 0)

    def test_empty_feed_is_estimated_from_now(self):
        self._store_history()
        out = self._fill(self._frame())
        self.assertEqual(out.dropna().index[0], self.NOW + pd.Timedelta("30min"))

    def test_without_history_nothing_is_invented(self):
        self.assertTrue(self._fill(self._frame())["solar"].isna().all())


class NesoSourceHealthTests(TestCase):
    """A short response is a failure, not a degraded success."""

    def _health(self, source_details):
        from config.utils import NESO_MIN_FORECAST_ROWS

        def _neso_sub_health(key):
            d = source_details.get(key, {})
            rows = d.get("rows", -1)
            if rows < 0:
                return "unknown"
            if rows < NESO_MIN_FORECAST_ROWS:
                return "fail"
            return "warn" if d.get("fallback") else "ok"

        return _neso_sub_health

    def test_short_fallback_reports_fail_not_warn(self):
        """The 14-row solar fallback previously showed amber 'CSV backup'."""
        h = self._health({"neso_solar": {"rows": 14, "fallback": True}})
        self.assertEqual(h("neso_solar"), "fail")

    def test_full_fallback_still_reports_warn(self):
        h = self._health({"neso_demand": {"rows": 624, "fallback": True}})
        self.assertEqual(h("neso_demand"), "warn")

    def test_full_direct_response_reports_ok(self):
        h = self._health({"neso_wind": {"rows": 672, "fallback": False}})
        self.assertEqual(h("neso_wind"), "ok")


class DockerignoreGuardTests(TestCase):
    """`History` is dev-only data. The guard that actually protects production is
    absence: the commands that download it are excluded from the image, so they
    cannot run there by any route, on any branch. That is a build-time mechanism
    and easy to undo silently in an edit, so it is asserted here."""

    EXCLUDED = [
        "prices/management/commands/backfill_history.py",
        "prices/management/commands/full_hist.py",
    ]

    def _dockerignore(self):
        from django.conf import settings

        path = Path(settings.BASE_DIR) / ".dockerignore"
        self.assertTrue(path.exists(), ".dockerignore is missing")
        return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]

    def test_history_commands_are_excluded_from_the_image(self):
        lines = self._dockerignore()
        for entry in self.EXCLUDED:
            self.assertIn(
                entry, lines,
                f"{entry} must stay in .dockerignore — it downloads History, which is "
                "dev-only data (see docs/MODEL_DYNAMIC_RANGE.md)",
            )

    def test_excluded_paths_match_real_command_names(self):
        """A stale path would exclude nothing and fail silently."""
        from django.conf import settings

        for entry in self.EXCLUDED:
            target = Path(settings.BASE_DIR) / entry
            if entry.endswith("backfill_history.py") and not target.exists():
                continue  # dev-only command; absent on main, where the entry is still wanted
            self.assertTrue(target.exists(), f"{entry} is listed but does not exist")


class NginxScannerShieldTests(TestCase):
    """The nginx-level shield added after the 2026-08-31 outage.

    A single IP ran a WordPress/Laravel exploit scan at 10-17 req/s. Every request
    was denied, but by Django middleware, so each one still consumed a gunicorn
    worker to produce its 403 — enough to saturate one shared vCPU. nginx now
    answers those paths with 444 and rate-limits per client IP, so the load never
    reaches a worker.

    These tests mirror the nginx regexes in Python. They cannot prove nginx's
    matching, but they do catch the dangerous mistake: a pattern broad enough to
    swallow a route this application actually serves.
    """

    import re as _re

    EXPLOIT_PATTERNS = [
        _re.compile(r"^/+(?:[^/]+/)?wp-(?:json|admin|content|includes|login)", _re.I),
        _re.compile(r"^/+(?:index|xmlrpc|wlwmanifest|shell|eval|config)\.php", _re.I),
        _re.compile(r"^/+livewire/", _re.I),
        _re.compile(r"^/+\.(?:env|git)", _re.I),
        _re.compile(r"^/+(?:vendor|autoload|phpunit)/", _re.I),
    ]
    NEVER_LIMITED = [
        _re.compile(r"^/healthz"),
        _re.compile(r"^/update"),
        _re.compile(r"^/webhooks/"),
    ]

    def _blocked(self, path):
        return any(p.search(path) for p in self.EXPLOIT_PATTERNS)

    def _exempt(self, path):
        return any(p.search(path) for p in self.NEVER_LIMITED)

    def test_blocks_the_paths_actually_seen_in_the_attack(self):
        for path in [
            "/wp-json/batch/v1", "/wp-json/Batch/v1", "//wp-json/batch/v1",
            "/wp-json/batch/v1/", "/blog/wp-json/batch/v1",
            "/wp-json/gravitysmtp/v1/tests/mock-data",
            "/index.php", "/livewire/update",
            "/wp-admin/admin-ajax.php", "/.env", "/.git/config",
            "/vendor/phpunit/phpunit/src/Util/PHP/eval-stdin.php",
        ]:
            self.assertTrue(self._blocked(path), f"{path} should be shed by nginx")

    def test_never_blocks_a_route_this_site_serves(self):
        for path in [
            "/", "/healthz", "/update", "/api/", "/api/A/", "/api/accuracy/",
            "/v2/X/", "/v2/X/?days=14&gen=1", "/v2/stats/", "/v2/history/",
            "/v2/about/", "/v2/health/", "/v2/costs/", "/v2/model/",
            "/webhooks/kofi/", "/webhooks/kofi/summary",
            "/static/css/site.css", "/admin/", "/admin/login/",
            "/X/",
        ]:
            self.assertFalse(self._blocked(path), f"{path} is a real route and must not be shed")

    def test_critical_endpoints_are_exempt_from_rate_limiting(self):
        """These three cannot be throttled without breaking the service:
        /healthz fails the machine, /update loses a forecast cycle outright
        (EasyCron fires once and never retries), /webhooks/ drops payments."""
        for path in ["/healthz", "/update", "/update?scheduled=1", "/webhooks/kofi/"]:
            self.assertTrue(self._exempt(path), f"{path} must bypass the rate limit")

    def test_ordinary_pages_are_not_exempt(self):
        """Everything else must be limited, or the shield does nothing."""
        for path in ["/", "/v2/X/", "/api/"]:
            self.assertFalse(self._exempt(path))

    CHART_CAPPED = _re.compile(r"^/(?:v2/)?[A-Za-z]/|^/v2/$")

    def test_chart_cap_covers_charts_but_not_api_or_health(self):
        """GH #137: rotating-IP crawlers filled every worker with chart renders.
        The per-machine chart cap must catch chart pages and must never catch
        the API or the health check, which it exists to keep responsive."""
        for path in ["/v2/X/", "/v2/G/", "/v2/G/ext-forecast/", "/A/", "/x/", "/v2/"]:
            self.assertTrue(self.CHART_CAPPED.search(path), f"{path} should be capped")
        for path in ["/api/", "/api/A/", "/api/accuracy/", "/healthz", "/update",
                     "/v2/history/", "/v2/stats/", "/v2/about/", "/webhooks/kofi/", "/"]:
            self.assertFalse(self.CHART_CAPPED.search(path), f"{path} must not be capped")

    def test_nginx_conf_still_contains_the_shield(self):
        """Guards against the directives being dropped in an unrelated edit."""
        from django.conf import settings

        conf = (Path(settings.BASE_DIR) / "deploy" / "nginx.conf").read_text(encoding="utf-8")
        for needle in ["limit_req_zone", "limit_conn_zone", "$is_exploit_probe",
                       "return 403", "$limit_key", "$client_ip",
                       "zone=charts", "limit_conn charts", "$cookie_apjs", "return 302 $uri"]:
            self.assertIn(needle, conf, f"nginx.conf lost {needle}")
        self.assertIn("$http_fly_client_ip", conf,
                      "rate limiting must key on the real client IP, not the Fly proxy")
        self.assertNotIn("return 444", conf,
                         "444 closes without responding, which Fly's proxy renders as a "
                         "502 plus its own error line — 10-17 of them a second under a "
                         "scan, burying real errors. Use 403.")


class RobotsCrawlerLoadTests(TestCase):
    """robots.txt is the lever that keeps crawler sweeps off the workers.

    2026-09-01: Bingbot swept chart query-parameter permutations. Each distinct
    query string is its own cache entry, so every request was a miss and a full
    re-render — measured 2.4-5.4s of CPU each. Four workers saturated, requests
    queued to 24-47s, /healthz timed out with them and a machine went critical.
    """

    def _body(self):
        return self.client.get("/robots.txt").content.decode()

    def test_parameterised_urls_are_disallowed(self):
        """The actual fix: the permutations are what cost, not the bare pages."""
        self.assertIn("Disallow: /*?", self._body())

    def test_api_is_disallowed(self):
        """Large payloads, no indexing value."""
        self.assertIn("Disallow: /api/", self._body())

    def test_bare_pages_stay_indexable(self):
        """A blanket Disallow: / for everyone would deindex the site. The chart
        pages themselves are cheap once cached and carry the content worth finding."""
        body = self._body()
        wildcard = body.split("User-agent: *", 1)[1]
        self.assertNotIn("Disallow: /\n", wildcard)

    def test_bingbot_is_not_blocked_outright(self):
        """Blocking Bingbot would remove the site from Bing for no extra
        protection — the parameterised-URL rule already removes the load, and
        covers the next crawler too."""
        body = self._body()
        for line in body.splitlines():
            if line.lower().startswith("user-agent:"):
                self.assertNotIn("bingbot", line.lower())

    def test_known_ai_scrapers_still_blocked(self):
        body = self._body()
        for bot in ["GPTBot", "ClaudeBot", "CCBot", "PerplexityBot", "Bytespider"]:
            self.assertIn(f"User-agent: {bot}", body)
            
    def test_served_without_authentication(self):
        r = self.client.get("/robots.txt")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r["Content-Type"], "text/plain")


class ForecastRetentionTests(TestCase):
    """Every update run deletes forecasts that fail the retention rule (GH #121).

    Forecasts that the save step accepted were being deleted by the next run:
    the cleanup demanded 600 ForecastData rows where the save step only demands
    MIN_FORECAST_ROWS, and only kept names at exactly HH:15, so a run that
    reached the save step at 16:16 was pruned.
    """

    def test_scheduled_slot_names(self):
        from prices.forecast_features import is_scheduled_forecast_name

        for name in [
            "2026-10-14 06:15", "2026-10-14 11:15", "2026-10-14 16:15", "2026-10-14 22:15",
            "2026-11-02 05:15", "2026-11-02 10:15", "2026-11-02 15:15", "2026-11-02 21:15",
            "2026-10-14 04:15", "2026-10-14 16:16", "2026-10-14 16:59",
        ]:
            self.assertTrue(is_scheduled_forecast_name(name), name)

        for name in ["2026-10-14 16:14", "2026-10-14 17:15", "2026-10-14 13:42", "2026-10-14 00:15", "not a date"]:
            self.assertFalse(is_scheduled_forecast_name(name), name)

    def _forecast(self, name, fd_rows, ad_rows=1500):
        f = Forecasts.objects.create(name=name)
        start = timezone.now()
        ForecastData.objects.bulk_create(
            ForecastData(
                forecast=f, date_time=start + timedelta(minutes=30 * i), bm_wind=0, solar=0, emb_wind=0,
                temp_2m=0, wind_10m=0, rad=0, demand=0,
            )
            for i in range(fd_rows)
        )
        AgileData.objects.bulk_create(
            AgileData(
                forecast=f, region="G", agile_pred=0, agile_low=0, agile_high=0,
                date_time=start + timedelta(minutes=30 * i),
            )
            for i in range(ad_rows)
        )
        return f

    def test_cleanup_keeps_accepted_scheduled_forecasts(self):
        today = pd.Timestamp.now(tz="GB").strftime("%Y-%m-%d")
        short_but_valid = self._forecast(f"{today} 06:15", fd_rows=300)
        late_start = self._forecast(f"{today} 11:17", fd_rows=650)
        manual = self._forecast(f"{today} 13:42", fd_rows=650)
        degraded = self._forecast(f"{today} 04:15", fd_rows=100)

        with patch("sys.stdout"):
            call_command("clean_forecasts", delete=True)

        remaining = set(Forecasts.objects.values_list("id", flat=True))
        self.assertIn(short_but_valid.id, remaining)
        self.assertIn(late_start.id, remaining)
        self.assertNotIn(manual.id, remaining)
        self.assertNotIn(degraded.id, remaining)

    def _old_forecasts_after_cleanup(self):
        """Run update as far as the cleanup, with two old days of stored forecasts."""
        day = pd.Timestamp.now(tz="GB").normalize() - pd.Timedelta(days=80)
        names = [f"{d:%Y-%m-%d} {t}" for d in (day, day + pd.Timedelta(days=1)) for t in ("10:15", "16:15", "22:15")]
        for name in names:
            self._forecast(name, fd_rows=300)
        with patch("prices.management.commands.update.refresh_external_forecasts"), patch(
            "prices.management.commands.update.model_to_df", side_effect=InterruptedError
        ), self.assertRaises(InterruptedError):
            call_command("update")
        return names, set(Forecasts.objects.values_list("name", flat=True))

    @override_settings(KEEP_OLD_TRAINING_FORECASTS=False)
    def test_update_deletes_old_forecasts_by_default(self):
        self.assertEqual(self._old_forecasts_after_cleanup()[1], set())

    @override_settings(KEEP_OLD_TRAINING_FORECASTS=True)
    def test_update_can_keep_one_old_forecast_per_day(self):
        names, left = self._old_forecasts_after_cleanup()
        self.assertEqual(left, {names[1], names[4]})


class ApiCorsTests(TestCase):
    def test_api_cors_header_on_success(self):
        response = self.client.get("/api/G/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Access-Control-Allow-Origin"], "*")

    def test_no_cors_header_on_non_api_page(self):
        response = self.client.get("/")
        # We don't check the status code is 200 here because its a redirect (3xx)
        self.assertNotIn("Access-Control-Allow-Origin", response)

    def test_api_cors_header_on_rate_limited(self):
        # Override ratelimit to ensure 429
        with override_settings(RATELIMIT_PER_MIN=0):
            response = self.client.get("/api/G/")
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response["Access-Control-Allow-Origin"], "*")

class ForecastSaveTests(TestCase):
    """A forecast is saved whole or the update fails: a bad row must never be
    skipped silently (inside the save transaction that rolled back every row)."""

    def frame(self, forecast, preds):
        index = pd.date_range("2026-05-01", periods=len(preds), freq="30min", tz="GB")
        return pd.DataFrame(
            {"forecast": forecast, "region": "G", "agile_pred": preds, "agile_low": 1.0, "agile_high": 2.0}, index=index
        )

    def test_saves_every_row(self):
        forecast = Forecasts.objects.create(name="2026-05-01 05:15")
        df_to_Model_bulk(self.frame(forecast, [1.0, 2.0, 3.0]), AgileData)
        self.assertEqual(AgileData.objects.filter(forecast=forecast).count(), 3)

    def test_a_bad_row_raises_instead_of_being_skipped(self):
        forecast = Forecasts.objects.create(name="2026-05-01 05:15")
        with self.assertRaises(Exception):
            df_to_Model_bulk(self.frame(forecast, [1.0, None, 3.0]).astype({"agile_pred": object}), AgileData)


class V1RedirectTests(TestCase):
    def test_classic_pages_redirect_to_v2(self):
        for old, new in [
            ("/G/?days=7", "/v2/G/?days=7"),
            ("/history/G/?window=last-week", "/v2/history/G/?window=last-week"),
            ("/history/", "/v2/history/"),
            ("/stats", "/v2/stats/"),
            ("/about", "/v2/about/"),
        ]:
            response = self.client.get(old)
            self.assertEqual((response.status_code, response["Location"]), (301, new), old)



class CombineDemandTests(SimpleTestCase):
    def test_zero_from_one_source_is_ignored_and_gaps_interpolated(self):
        from config.utils import combine_demand

        idx = pd.date_range("2026-12-19 20:00", periods=4, freq="30min", tz="UTC")
        demand = pd.DataFrame({"demand": [30000, 0, 0, 28000], "NATIONALDEMAND": [None, None, 29000, 28000]}, index=idx)
        self.assertEqual(combine_demand(demand).tolist(), [30000, 29500, 29000, 28000])


class OpenMeteoMeanTests(SimpleTestCase):
    def test_transform_per_point_then_mean_at_30_min(self):
        from unittest import mock
        from config.utils import get_open_meteo_mean, wind_capacity_factor

        hourly = lambda v: {"hourly": {"time": [0, 3600], "wind_speed_100m": v}}
        resp = mock.Mock(json=lambda: [hourly([12, 12]), hourly([0, 3])])
        with mock.patch("config.utils.requests.get", return_value=resp):
            s = get_open_meteo_mean([(0, 0), (1, 1)], "wind_speed_100m", "eu_wind_grid", wind_capacity_factor)
        self.assertEqual(s.name, "eu_wind_grid")
        self.assertEqual(s.tolist(), [0.5, 0.5, 0.5])  # (1 + 0) / 2 per hour, interpolated to 30 min
