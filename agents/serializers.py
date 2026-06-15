from __future__ import annotations

from rest_framework import serializers

from agents.models import AgentRun


class AgentRunCreateSerializer(serializers.Serializer):
    graph = serializers.ChoiceField(choices=AgentRun.Graph.choices)
    project_id = serializers.IntegerField(min_value=1)
    config = serializers.DictField(required=False, default=dict)


class AgentRunResumeSerializer(serializers.Serializer):
    node = serializers.CharField()
    decision = serializers.DictField()


class AgentRunSerializer(serializers.Serializer):
    id = serializers.UUIDField()
    graph = serializers.CharField()
    status = serializers.CharField()
    current_node = serializers.CharField(allow_blank=True)
    config = serializers.JSONField()
    stats = serializers.JSONField()
    error = serializers.CharField(allow_blank=True)
    related_job_id = serializers.IntegerField(allow_null=True)
    mapping_job_id = serializers.IntegerField(allow_null=True)
    gap_detection_job_id = serializers.IntegerField(allow_null=True)
    # Live stats of the sub-jobs (only while the run is active) so the UI can
    # show per-stage progress; null for terminal runs (use `stats`).
    mapping_stats = serializers.JSONField(allow_null=True)
    gap_detection_stats = serializers.JSONField(allow_null=True)
    pending_review = serializers.JSONField(allow_null=True)
    metrics = serializers.JSONField()
    created_at = serializers.DateTimeField()
    updated_at = serializers.DateTimeField()
    finished_at = serializers.DateTimeField(allow_null=True)


class AgentRunCreatedSerializer(serializers.Serializer):
    run_id = serializers.UUIDField()
    status = serializers.CharField()
