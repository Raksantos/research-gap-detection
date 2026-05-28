from __future__ import annotations

from rest_framework import serializers

from ingestion.services import ALL_SOURCES, DEFAULT_LIMIT, DEFAULT_SOURCES, MAX_LIMIT


class SearchRequestSerializer(serializers.Serializer):
    project_id = serializers.IntegerField(min_value=1)
    query = serializers.CharField(min_length=1, max_length=500)
    sources = serializers.ListField(
        child=serializers.ChoiceField(choices=ALL_SOURCES),
        required=False,
        default=lambda: list(DEFAULT_SOURCES),
    )
    limit = serializers.IntegerField(
        required=False, default=DEFAULT_LIMIT, min_value=1, max_value=MAX_LIMIT
    )
    dedupe = serializers.BooleanField(required=False, default=True)
    persist = serializers.BooleanField(required=False, default=True)
    year_min = serializers.IntegerField(required=False, allow_null=True)
    year_max = serializers.IntegerField(required=False, allow_null=True)
    require_abstract = serializers.BooleanField(required=False, default=False)


class DocumentSerializer(serializers.Serializer):
    source = serializers.CharField()
    external_id = serializers.CharField()
    title = serializers.CharField()
    abstract = serializers.CharField(allow_null=True, required=False)
    authors = serializers.ListField(child=serializers.CharField())
    year = serializers.IntegerField(allow_null=True, required=False)
    doi = serializers.CharField(allow_null=True, required=False)
    keywords = serializers.ListField(child=serializers.CharField())
    url = serializers.CharField(allow_null=True, required=False)


class SearchResponseSerializer(serializers.Serializer):
    documents = DocumentSerializer(many=True)
    per_source_counts = serializers.DictField(child=serializers.IntegerField())
    filtered_out = serializers.IntegerField()
    duplicates_collapsed = serializers.IntegerField()
    persisted = serializers.IntegerField()


class RunIngestionResponseSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    status = serializers.CharField()
    task_id = serializers.CharField(allow_null=True, required=False)


class IngestionJobSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    status = serializers.CharField()
    query = serializers.CharField()
    sources = serializers.ListField(child=serializers.CharField())
    limit = serializers.IntegerField()
    params = serializers.DictField()
    stats = serializers.DictField()
    result_count = serializers.IntegerField()
    error = serializers.CharField(allow_blank=True)
    created_at = serializers.DateTimeField()
    finished_at = serializers.DateTimeField(allow_null=True)


class IngestionJobListSerializer(serializers.Serializer):
    total = serializers.IntegerField()
    jobs = IngestionJobSerializer(many=True)
