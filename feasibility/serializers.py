from __future__ import annotations

from rest_framework import serializers


class FeasibilityAssessRequestSerializer(serializers.Serializer):
    gap_detection_job_id = serializers.IntegerField(min_value=1)
    weights = serializers.DictField(
        child=serializers.FloatField(min_value=0.0), required=False
    )
    max_gaps = serializers.IntegerField(required=False, min_value=1)
    force_refresh = serializers.BooleanField(required=False, default=False)
    llm_model = serializers.CharField(required=False, allow_blank=False)


class FeasibilityAssessmentSerializer(serializers.Serializer):
    gap_id = serializers.IntegerField()
    gap_detection_job_id = serializers.IntegerField()
    overall_score = serializers.FloatField()
    dataset_score = serializers.FloatField()
    benchmark_score = serializers.FloatField()
    framework_score = serializers.FloatField()
    cost_score = serializers.FloatField()
    complexity_score = serializers.FloatField()
    maturity_score = serializers.FloatField()
    cost_tier = serializers.CharField()
    complexity_tier = serializers.CharField()
    maturity_tier = serializers.CharField()
    matched_datasets = serializers.JSONField()
    matched_benchmarks = serializers.JSONField()
    matched_frameworks = serializers.JSONField()
    justification = serializers.CharField(allow_blank=True)
    is_attackable = serializers.BooleanField()
    attackable_reasoning = serializers.CharField(allow_blank=True)
    area_constraints = serializers.JSONField()
    llm_model = serializers.CharField()
    config = serializers.JSONField()
    llm_raw = serializers.JSONField()
    updated_at = serializers.DateTimeField()


class FeasibilityAssessResponseSerializer(serializers.Serializer):
    gap_detection_job_id = serializers.IntegerField()
    assessed_count = serializers.IntegerField()
    weights = serializers.JSONField()
    assessments = FeasibilityAssessmentSerializer(many=True)
