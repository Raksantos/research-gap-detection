from django.contrib import admin

from feasibility.models import ExternalLookupCache, FeasibilityAssessment


@admin.register(FeasibilityAssessment)
class FeasibilityAssessmentAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "gap_id",
        "overall_score",
        "cost_tier",
        "complexity_tier",
        "llm_model",
        "updated_at",
    )
    list_filter = ("cost_tier", "complexity_tier", "llm_model")
    search_fields = ("gap__summary", "justification")


@admin.register(ExternalLookupCache)
class ExternalLookupCacheAdmin(admin.ModelAdmin):
    list_display = ("id", "provider", "status_code", "created_at")
    list_filter = ("provider", "status_code")
    search_fields = ("query", "key")
