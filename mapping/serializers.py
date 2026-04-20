from __future__ import annotations

from rest_framework import serializers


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
