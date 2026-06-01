from __future__ import annotations

from rest_framework import serializers


class RunGapDetectionRequestSerializer(serializers.Serializer):
    mapping_job_id = serializers.IntegerField(min_value=1)
    llm_model = serializers.CharField(required=False, allow_blank=False)
    rarity_threshold = serializers.FloatField(
        required=False, min_value=0.0, max_value=1.0
    )
    max_gaps = serializers.IntegerField(required=False, min_value=1)


class RunGapDetectionResponseSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    status = serializers.CharField()
    task_id = serializers.CharField(allow_null=True, required=False)


class GapDetectionJobSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    status = serializers.CharField()
    mapping_job_id = serializers.IntegerField()
    llm_model = serializers.CharField(allow_blank=True)
    llm_base_url = serializers.CharField(allow_blank=True)
    config = serializers.JSONField()
    stats = serializers.JSONField()
    error = serializers.CharField(allow_blank=True)
    created_at = serializers.DateTimeField()
    finished_at = serializers.DateTimeField(allow_null=True)


class GapDetectionJobListSerializer(serializers.Serializer):
    total = serializers.IntegerField()
    jobs = GapDetectionJobSerializer(many=True)


class EntityRefSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    type = serializers.CharField()
    name = serializers.CharField()


class GapListItemSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    type = serializers.CharField()
    entity_a = EntityRefSerializer(allow_null=True)
    entity_b = EntityRefSerializer(allow_null=True)
    rarity_score = serializers.FloatField()
    support_count = serializers.IntegerField()
    summary = serializers.CharField(allow_blank=True)


class GapsResponseSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    total = serializers.IntegerField()
    gaps = GapListItemSerializer(many=True)


class GapEvidenceSerializer(serializers.Serializer):
    document_id = serializers.IntegerField()
    title = serializers.CharField(allow_blank=True)
    doi = serializers.CharField(allow_null=True, required=False)
    url = serializers.CharField(allow_null=True, required=False)
    phrase_type = serializers.CharField()
    quote = serializers.CharField(allow_blank=True)
    llm_confidence = serializers.FloatField()


class GapDetailSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    job_id = serializers.IntegerField()
    type = serializers.CharField()
    entity_a = EntityRefSerializer(allow_null=True)
    entity_b = EntityRefSerializer(allow_null=True)
    rarity_score = serializers.FloatField()
    support_count = serializers.IntegerField()
    summary = serializers.CharField(allow_blank=True)
    rationale = serializers.CharField(allow_blank=True)
    evidence = GapEvidenceSerializer(many=True)


class ConfidenceSerializer(serializers.Serializer):
    level = serializers.CharField()
    reason = serializers.CharField()


class InferredOpportunitySerializer(serializers.Serializer):
    summary = serializers.CharField(allow_blank=True)
    rationale = serializers.CharField(allow_blank=True)


class FeasibilityReportSerializer(serializers.Serializer):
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


class OpportunitySerializer(serializers.Serializer):
    rank = serializers.IntegerField(allow_null=True)
    gap_id = serializers.IntegerField()
    type = serializers.CharField()
    entity_a = EntityRefSerializer(allow_null=True)
    entity_b = EntityRefSerializer(allow_null=True)
    confidence = ConfidenceSerializer()
    inferred = InferredOpportunitySerializer()
    rarity_score = serializers.FloatField()
    support_count = serializers.IntegerField()
    feasibility = FeasibilityReportSerializer(allow_null=True)
    extracted_facts = GapEvidenceSerializer(many=True)


class GapReportSerializer(serializers.Serializer):
    job_id = serializers.IntegerField()
    generated_at = serializers.CharField()
    confidence_summary = serializers.JSONField()
    metrics = serializers.JSONField()
    opportunities = OpportunitySerializer(many=True)
