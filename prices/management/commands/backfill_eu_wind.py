"""
Backfill the continental inputs (eu_wind_cf, and the EU_INPUTS fields eu_wind_grid and eu_temp) on
historical ForecastData from Open-Meteo's Previous Runs API, so training rows see them *as they were
forecast* (not the outturn, as backfill_fr_weather does). Rows still in the future take the live forecast.
"""
import pandas as pd

from django.core.management.base import BaseCommand

from config.utils import EU_INPUTS, EU_WIND_POINTS, get_open_meteo_mean, wind_capacity_factor
from prices.models import ForecastData

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
BATCH_SIZE = 2000
FIELDS = {"eu_wind_cf": (EU_WIND_POINTS, "wind_speed_100m", wind_capacity_factor), **EU_INPUTS}


class Command(BaseCommand):
    help = "Backfill continental inputs on ForecastData from Open-Meteo previous ECMWF runs"

    def add_arguments(self, parser):
        parser.add_argument("--force", action="store_true", help="Overwrite existing values")
        parser.add_argument("--days", type=int, help="Only rows from the last N days")
        parser.add_argument("--field", action="append", choices=list(FIELDS), help="Only these fields (default: all)")

    def handle(self, *args, **options):
        for field in options.get("field") or FIELDS:
            self.backfill(field, *FIELDS[field], options)

    def backfill(self, field, points, variable, transform, options):
        qs = ForecastData.objects.all() if options["force"] else ForecastData.objects.filter(**{f"{field}__isnull": True})
        if options.get("days"):
            qs = qs.filter(date_time__gte=pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=options["days"]))
        rows = pd.DataFrame(qs.values_list("pk", "date_time"), columns=["pk", "date_time"])
        if rows.empty:
            self.stdout.write(f"{field}: nothing to backfill.")
            return

        # shortcut: one 24-48 h lead (previous_day1) for every row — it matches the 22-46 h training
        # window; holdout/long-horizon rows get a too-good value. Use previous_dayN by row horizon if
        # the training window is widened.
        values = get_open_meteo_mean(
            points, f"{variable}_previous_day1", field, transform, url=PREVIOUS_RUNS_URL,
            start_date=rows.date_time.min().strftime("%Y-%m-%d"),
            end_date=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        )
        values = pd.concat([values, get_open_meteo_mean(points, variable, field, transform)]).sort_index()
        values = values[~values.index.duplicated(keep="first")]
        if values.empty:
            self.stdout.write(self.style.ERROR(f"{field}: no data fetched — nothing to do."))
            return

        rows[field] = values.reindex(pd.DatetimeIndex(rows.date_time), method="nearest").to_numpy()
        updated = 0
        for start in range(0, len(rows), BATCH_SIZE):
            batch = [ForecastData(pk=r.pk, **{field: float(getattr(r, field))}) for r in rows.iloc[start:start + BATCH_SIZE].itertuples()]
            ForecastData.objects.bulk_update(batch, [field])
            updated += len(batch)
        self.stdout.write(self.style.SUCCESS(f"{field}: updated {updated} rows."))
