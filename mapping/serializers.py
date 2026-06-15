from __future__ import annotations

from rest_framework import serializers

from ingestion.services import ALL_SOURCES


class TopicSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    job_id = serializers.IntegerField()
    label = serializers.CharField()
    keywords = serializers.ListField(child=serializers.CharField())
    size = serializers.IntegerField()


class TopicsResponseSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    job_status = serializers.CharField()
    topics = TopicSerializer(many=True)


class EntitySerializer(serializers.Serializer):
    id = serializers.IntegerField()
    type = serializers.CharField()
    name = serializers.CharField()
    normalized_name = serializers.CharField()
    document_count = serializers.IntegerField()


class EntitiesResponseSerializer(serializers.Serializer):
    type = serializers.CharField(required=False, allow_null=True)
    total = serializers.IntegerField()
    entities = EntitySerializer(many=True)


class CoOccurrenceEndpointSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    type = serializers.CharField()
    name = serializers.CharField()


class CoOccurrenceEdgeSerializer(serializers.Serializer):
    entity_a = CoOccurrenceEndpointSerializer()
    entity_b = CoOccurrenceEndpointSerializer()
    weight = serializers.IntegerField()


class CoOccurrencesResponseSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    total = serializers.IntegerField()
    edges = CoOccurrenceEdgeSerializer(many=True)


class RunMappingRequestSerializer(serializers.Serializer):
    project_id = serializers.IntegerField(min_value=1)
    # Restrict the mapping run to documents from these sources. Empty/omitted
    # means "all persisted documents" (no source filter).
    sources = serializers.ListField(
        child=serializers.ChoiceField(choices=ALL_SOURCES),
        required=False,
        allow_empty=True,
    )
    limit = serializers.IntegerField(required=False, min_value=1)
    model = serializers.CharField(required=False, allow_blank=False)
    min_topic_size = serializers.IntegerField(required=False, min_value=2)
    top_n_words = serializers.IntegerField(required=False, min_value=1)


class MappingJobSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    status = serializers.CharField()
    created_at = serializers.DateTimeField()
    finished_at = serializers.DateTimeField(allow_null=True)
    document_filter = serializers.JSONField()
    stats = serializers.JSONField()
    error = serializers.CharField(allow_blank=True)


class MappingJobListSerializer(serializers.Serializer):
    total = serializers.IntegerField()
    jobs = MappingJobSerializer(many=True)


class RunMappingResponseSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    status = serializers.CharField()
    task_id = serializers.CharField(allow_null=True, required=False)


class SummaryTopicSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    label = serializers.CharField()
    keywords = serializers.ListField(child=serializers.CharField())
    size = serializers.IntegerField()


class SummaryEntitySerializer(serializers.Serializer):
    id = serializers.IntegerField()
    type = serializers.CharField()
    name = serializers.CharField()
    document_count = serializers.IntegerField()


class SummaryCoOccurrenceSerializer(serializers.Serializer):
    entity_a = CoOccurrenceEndpointSerializer()
    entity_b = CoOccurrenceEndpointSerializer()
    weight = serializers.IntegerField()


class MappingSummarySerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    status = serializers.CharField()
    stats = serializers.JSONField()
    topics = SummaryTopicSerializer(many=True)
    top_methods = SummaryEntitySerializer(many=True)
    top_datasets = SummaryEntitySerializer(many=True)
    top_tasks = SummaryEntitySerializer(many=True)
    top_metrics = SummaryEntitySerializer(many=True)
    top_cooccurrences = SummaryCoOccurrenceSerializer(many=True)
