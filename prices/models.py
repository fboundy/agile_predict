from django.db import models
from django.urls import reverse


class UpdateJob(models.Model):
    JOB_UPDATE = "update"
    JOB_LATEST_AGILE = "latest_agile"

    JOB_TYPE_CHOICES = [
        (JOB_UPDATE, "Full update"),
        (JOB_LATEST_AGILE, "Latest Agile prices"),
    ]

    STATUS_PENDING = "pending"
    STATUS_RUNNING = "running"
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"

    STATUS_CHOICES = [
        (STATUS_PENDING, "Pending"),
        (STATUS_RUNNING, "Running"),
        (STATUS_COMPLETED, "Completed"),
        (STATUS_FAILED, "Failed"),
    ]

    job_type = models.CharField(max_length=32, choices=JOB_TYPE_CHOICES, default=JOB_UPDATE)
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=STATUS_PENDING)
    options = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True)
    log_file = models.CharField(max_length=255, blank=True)
    requested_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-requested_at"]

    def __str__(self):
        return f"{self.id}: {self.job_type} {self.status}"


class PlotImage(models.Model):
    filename = models.CharField(max_length=255, unique=True)
    content_type = models.CharField(max_length=64, default="image/png")
    content = models.BinaryField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["filename"]

    def __str__(self):
        return self.filename


class ExternalForecast(models.Model):
    SOURCE_AGILEFORECAST = "agileforecast"
    SOURCE_X2R = "x2r"
    SOURCE_AGILELAB = "agilelab"  # dropped Dec 2026; stored rows expire by themselves, remove with the next migration

    SOURCE_CHOICES = [
        (SOURCE_AGILEFORECAST, "AgileForecast"),
        (SOURCE_X2R, "X2R"),
        (SOURCE_AGILELAB, "AgileLab"),
    ]

    source = models.CharField(max_length=32, choices=SOURCE_CHOICES)
    region = models.CharField(max_length=2)
    forecast_name = models.CharField(max_length=128, blank=True)
    source_created_at = models.DateTimeField()
    downloaded_at = models.DateTimeField(auto_now_add=True)
    date_time = models.DateTimeField()
    agile_pred = models.FloatField()
    agile_low = models.FloatField(null=True, blank=True)
    agile_high = models.FloatField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["source", "region", "source_created_at"]),
            models.Index(fields=["source", "region", "date_time"]),
        ]
        unique_together = ("source", "region", "source_created_at", "date_time")



class Forecasts(models.Model):
    name = models.CharField(unique=True, max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)
    mean = models.FloatField(null=True)
    stdev = models.FloatField(null=True)

    def __str__(self):
        return self.name


class PriceHistory(models.Model):
    date_time = models.DateTimeField(unique=True)
    day_ahead = models.FloatField()
    agile = models.FloatField()


class AgileData(models.Model):
    forecast = models.ForeignKey(Forecasts, related_name="prices", on_delete=models.CASCADE)
    region = models.CharField(max_length=1)
    agile_pred = models.FloatField()
    agile_low = models.FloatField()
    agile_high = models.FloatField()
    date_time = models.DateTimeField()

    class Meta:
        indexes = [
            models.Index(fields=["region", "date_time"]),
        ]

    def get_absolute_url(self):
        return reverse("graph", kwargs={"region": self.region})


class History(models.Model):
    date_time = models.DateTimeField(unique=True)
    total_wind = models.FloatField()
    bm_wind = models.FloatField()
    solar = models.FloatField()
    nuclear = models.FloatField(default=0)
    gas_ttf = models.FloatField(null=True, blank=True)
    temp_2m = models.FloatField()
    wind_10m = models.FloatField()
    rad = models.FloatField()
    demand = models.FloatField()
    # other_gen_capacity = models.FloatField()
    # intercon_capacity = models.FloatField()


class ForecastData(models.Model):
    forecast = models.ForeignKey(Forecasts, related_name="data", on_delete=models.CASCADE)
    date_time = models.DateTimeField()
    day_ahead = models.FloatField(null=True)
    day_ahead_low = models.FloatField(null=True, blank=True)
    day_ahead_high = models.FloatField(null=True, blank=True)
    day_ahead_classified = models.FloatField(null=True, blank=True)
    day_ahead_extra_trees = models.FloatField(null=True, blank=True)
    plunge_probability = models.FloatField(null=True, blank=True)
    bm_wind = models.FloatField()
    solar = models.FloatField()
    emb_wind = models.FloatField()
    nuclear = models.FloatField(default=0)
    gas_availability = models.FloatField(null=True, blank=True)
    gas_ttf = models.FloatField(null=True, blank=True)
    temp_2m = models.FloatField()
    wind_10m = models.FloatField()
    rad = models.FloatField()
    demand = models.FloatField()
    fr_nuclear = models.FloatField(null=True, blank=True)
    dispatchable_capacity = models.FloatField(null=True, blank=True)
    opmr_national_surplus = models.FloatField(null=True, blank=True)
    melngc_margin = models.FloatField(null=True, blank=True)
    fr_wind = models.FloatField(null=True, blank=True)
    fr_rad = models.FloatField(null=True, blank=True)
    eu_wind_cf = models.FloatField(null=True, blank=True)
    eu_wind_grid = models.FloatField(null=True, blank=True)
    eu_temp = models.FloatField(null=True, blank=True)
    shap_top_features = models.JSONField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["date_time"]),
        ]

    # def __str__(self):
    #     return f"{self.date_time.strftime('%Y-%m-%dT%H:%M%Z') {self.agile:5.2f}}"


class KofiPayment(models.Model):
    """A Ko-fi support payment, recorded via the Ko-fi webhook (or entered
    manually in the admin). Feeds the dev-only costs/revenue page."""

    kofi_transaction_id = models.CharField(max_length=64, unique=True)
    message_id = models.CharField(max_length=64, blank=True)
    timestamp = models.DateTimeField()
    payment_type = models.CharField(max_length=32, blank=True)  # Donation / Subscription / Shop Order
    from_name = models.CharField(max_length=128, blank=True)
    message = models.TextField(blank=True)
    amount = models.DecimalField(max_digits=8, decimal_places=2)
    currency = models.CharField(max_length=3, default="GBP")
    is_public = models.BooleanField(default=True)
    is_subscription_payment = models.BooleanField(default=False)
    received_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-timestamp"]

    def __str__(self):
        return f"{self.from_name or 'anon'} {self.amount} {self.currency} @ {self.timestamp:%Y-%m-%d}"
