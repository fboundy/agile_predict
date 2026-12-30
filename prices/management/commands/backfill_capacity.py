"""
Rebuild dispatchable_capacity and opmr_national_surplus on every stored forecast from Elexon, as published
when each forecast was made. Run once when moving a database from NESO's OPMR file to Elexon, so training
rows and live inputs are on the same scale (docs/PRICE_DRIVERS_2026_12.md §10).
"""
import pandas as pd

from django.core.management.base import BaseCommand

from config.utils import capacity_known_at, get_elexon_capacity
from prices.models import ForecastData, Forecasts

FIELDS = ["dispatchable_capacity", "opmr_national_surplus"]


class Command(BaseCommand):
    help = "Rebuild the capacity inputs on stored forecasts from Elexon"

    def handle(self, *args, **options):
        forecasts = list(Forecasts.objects.filter(data__isnull=False).distinct().order_by("created_at"))
        if not forecasts:
            return
        first, last = (pd.Timestamp(f.created_at) for f in (forecasts[0], forecasts[-1]))
        capacity = get_elexon_capacity(first - pd.Timedelta("3D"), last)
        blank = 0
        for forecast in forecasts:
            daily = capacity_known_at(capacity, pd.Timestamp(forecast.created_at))
            # One UPDATE per day: every slot of a UTC day has the same value.
            days = pd.date_range(*(pd.Timestamp(t).tz_convert("UTC").normalize() for t in (
                forecast.data.order_by("date_time").first().date_time, forecast.data.order_by("-date_time").first().date_time)))
            for day, row in daily.reindex(days).iterrows():
                values = {f: None if pd.isna(row[f]) else row[f] for f in FIELDS}
                blank += values["dispatchable_capacity"] is None
                ForecastData.objects.filter(forecast=forecast, date_time__gte=day, date_time__lt=day + pd.Timedelta("1D")).update(**values)
        self.stdout.write(self.style.SUCCESS(f"Rebuilt {len(forecasts)} forecasts; {blank} forecast days had no Elexon value"))
