# Generated manually for Etapa 4 feasibility assessment.

import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True

    dependencies = [
        ("gaps", "0001_initial"),
    ]

    operations = [
        migrations.CreateModel(
            name="ExternalLookupCache",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("provider", models.CharField(max_length=32)),
                ("query", models.TextField()),
                ("key", models.CharField(max_length=64, unique=True)),
                ("response", models.JSONField()),
                ("status_code", models.IntegerField()),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "indexes": [
                    models.Index(
                        fields=["provider", "created_at"],
                        name="feasibility_provide_84a110_idx",
                    )
                ],
            },
        ),
        migrations.CreateModel(
            name="FeasibilityAssessment",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("dataset_score", models.FloatField(default=0.0)),
                ("benchmark_score", models.FloatField(default=0.0)),
                ("framework_score", models.FloatField(default=0.0)),
                ("cost_score", models.FloatField(default=0.0)),
                ("complexity_score", models.FloatField(default=0.0)),
                ("overall_score", models.FloatField(default=0.0)),
                (
                    "cost_tier",
                    models.CharField(
                        choices=[
                            ("low", "Low"),
                            ("med", "Med"),
                            ("high", "High"),
                        ],
                        max_length=8,
                    ),
                ),
                (
                    "complexity_tier",
                    models.CharField(
                        choices=[
                            ("low", "Low"),
                            ("med", "Med"),
                            ("high", "High"),
                        ],
                        max_length=8,
                    ),
                ),
                ("matched_datasets", models.JSONField(blank=True, default=list)),
                ("matched_benchmarks", models.JSONField(blank=True, default=list)),
                ("matched_frameworks", models.JSONField(blank=True, default=list)),
                ("justification", models.TextField(blank=True, default="")),
                ("config", models.JSONField(blank=True, default=dict)),
                ("llm_model", models.CharField(max_length=64)),
                ("llm_raw", models.JSONField(blank=True, default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                (
                    "gap",
                    models.OneToOneField(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="feasibility_assessment",
                        to="gaps.gap",
                    ),
                ),
            ],
            options={
                "indexes": [
                    models.Index(fields=["gap"], name="feasibility_gap_id_aa7522_idx"),
                    models.Index(
                        fields=["-overall_score"],
                        name="feasibility_overall_6fbb12_idx",
                    ),
                ],
            },
        ),
    ]
