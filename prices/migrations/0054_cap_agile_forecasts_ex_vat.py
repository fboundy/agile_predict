from django.db import migrations
from django.db.models import Q
from datetime import datetime, timezone

# Mirrors config.utils.AGILE_IMPORT_CAP_EX_VAT and the VAT step; a migration must not import app code.
CAP_EX_VAT = 95.23
VAT_ZERO_FROM = datetime(2026, 9, 30, 23, 0, tzinfo=timezone.utc)  # 00:00 UK, 1 Oct 2026


def recap_stored_forecasts(apps, schema_editor):
    """0053 clipped at 100p; the real cap is 95.23p ex-VAT (99.9915p at 5% VAT, 95.23p at 0%).
    Region Z holds raw day-ahead prices in £/MWh, which the cap does not cover."""
    AgileData = apps.get_model("prices", "AgileData")
    rows = AgileData.objects.exclude(region="Z")
    for when, cap in ((Q(date_time__lt=VAT_ZERO_FROM), round(CAP_EX_VAT * 1.05, 4)), (Q(date_time__gte=VAT_ZERO_FROM), CAP_EX_VAT)):
        for field in ("agile_pred", "agile_low", "agile_high"):
            rows.filter(when, **{f"{field}__gt": cap}).update(**{field: cap})


class Migration(migrations.Migration):
    dependencies = [("prices", "0053_cap_agile_forecasts")]
    operations = [migrations.RunPython(recap_stored_forecasts, migrations.RunPython.noop)]
