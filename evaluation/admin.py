from django.contrib import admin

from evaluation.models import EvaluationRun, ExpertLabel


@admin.register(ExpertLabel)
class ExpertLabelAdmin(admin.ModelAdmin):
    list_display = ("id", "gap", "evaluator", "relevance", "is_plausible", "is_trivial")
    list_filter = ("relevance", "is_plausible", "is_novel", "is_trivial")
    search_fields = ("gap__id", "notes")
    raw_id_fields = ("gap", "evaluator")


@admin.register(EvaluationRun)
class EvaluationRunAdmin(admin.ModelAdmin):
    list_display = ("id", "job", "total_gaps", "labeled_gaps", "created_at")
    list_filter = ("created_at",)
    raw_id_fields = ("job",)
