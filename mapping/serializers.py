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
