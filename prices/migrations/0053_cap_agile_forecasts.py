from django.db import migrations

# Mirrors config.utils.AGILE_IMPORT_CAP; a migration must not import app code that can change.
CAP = 100


def cap_stored_forecasts(apps, schema_editor):
    """Clip Agile import forecasts written before the 100p/kWh cap was applied.
    Region Z holds raw day-ahead prices in £/MWh, which the cap does not cover."""
    AgileData = apps.get_model("prices", "AgileData")
    for field in ("agile_pred", "agile_low", "agile_high"):
        AgileData.objects.exclude(region="Z").filter(**{f"{field}__gt": CAP}).update(**{field: CAP})


class Migration(migrations.Migration):
    dependencies = [("prices", "0052_externalforecast_agilelab")]
    operations = [migrations.RunPython(cap_stored_forecasts, migrations.RunPython.noop)]
