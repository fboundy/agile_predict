"""Switch prod to full_fr_eu (docs/PRICE_DRIVERS_2026_12.md §4): backfill eu_wind_cf on rows from
before collection started (v155, 30 Oct) inside the training window, then store full_fr_eu as the
feature set that update runs use when no --feature_set is passed (scheduled and catch-up runs)."""
from django.core.management import call_command
from django.db import migrations
from django.utils import timezone


def forwards(apps, schema_editor):
    UpdateJob = apps.get_model("prices", "UpdateJob")
    job = UpdateJob.objects.filter(job_type="update").order_by("-requested_at").first()
    if job is None:  # fresh database (tests): nothing to switch
        return
    call_command("backfill_eu_wind", days=75, field=["eu_wind_cf"])  # later fields need later migrations
    job.options["feature_experiment"] = {
        "date": timezone.now().isoformat(),
        "feature_set": "full_fr_eu",
        "results": {},  # no experiment ran; empty hides the stats-page chart rather than crash it
    }
    job.save(update_fields=["options"])


class Migration(migrations.Migration):
    dependencies = [("prices", "0055_forecastdata_day_ahead_band")]
    operations = [migrations.RunPython(forwards, migrations.RunPython.noop)]
