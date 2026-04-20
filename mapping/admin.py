from django.contrib import admin

from mapping.models import (
    Cluster,
    CoOccurrence,
    DocumentCluster,
    DocumentEmbedding,
    DocumentEntity,
    Entity,
    MappingJob,
)


@admin.register(MappingJob)
class MappingJobAdmin(admin.ModelAdmin):
    list_display = ("id", "status", "created_at", "finished_at")
    list_filter = ("status",)
    readonly_fields = ("created_at", "finished_at")


@admin.register(Cluster)
class ClusterAdmin(admin.ModelAdmin):
    list_display = ("id", "job", "label", "size")
    list_filter = ("job",)
    search_fields = ("label",)


@admin.register(Entity)
class EntityAdmin(admin.ModelAdmin):
    list_display = ("id", "type", "normalized_name", "name")
    list_filter = ("type",)
    search_fields = ("name", "normalized_name")


@admin.register(CoOccurrence)
class CoOccurrenceAdmin(admin.ModelAdmin):
    list_display = ("id", "job", "entity_a", "entity_b", "weight")
    list_filter = ("job",)


admin.site.register(DocumentEmbedding)
admin.site.register(DocumentCluster)
admin.site.register(DocumentEntity)
