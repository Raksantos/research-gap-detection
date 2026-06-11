from rest_framework import serializers


class EvaluateRequestSerializer(serializers.Serializer):
    gap_detection_job_id = serializers.IntegerField()
    k_values = serializers.ListField(
        child=serializers.IntegerField(min_value=1), required=False
    )
    min_relevance = serializers.FloatField(required=False, min_value=1, max_value=5)
    max_trivial_fraction = serializers.FloatField(
        required=False, min_value=0, max_value=1
    )


class EvaluationRunSummarySerializer(serializers.Serializer):
    id = serializers.IntegerField()
    job_id = serializers.IntegerField()
    total_gaps = serializers.IntegerField()
    labeled_gaps = serializers.IntegerField()
    created_at = serializers.DateTimeField()


class EvaluationRunListSerializer(serializers.Serializer):
    total = serializers.IntegerField()
    runs = EvaluationRunSummarySerializer(many=True)


class EvaluationResultSerializer(serializers.Serializer):
    """The full metrics table, returned top-level by both ``/run/`` (compute)
    and ``/runs/{id}/`` (retrieve). The nested blocks are dynamic, so they are
    surfaced as opaque objects rather than a rigid schema."""

    job_id = serializers.IntegerField()
    config = serializers.JSONField()
    coverage = serializers.JSONField()
    descriptive = serializers.JSONField()
    quality = serializers.JSONField()
    quality_note = serializers.CharField(allow_blank=True)
    deferred_strategies = serializers.JSONField()
    evaluation_run_id = serializers.IntegerField(required=False)
    # Present only on the retrieve endpoint.
    id = serializers.IntegerField(required=False)
    created_at = serializers.DateTimeField(required=False)


class ExpertLabelWriteSerializer(serializers.Serializer):
    gap_id = serializers.IntegerField()
    relevance = serializers.IntegerField(min_value=1, max_value=5)
    is_plausible = serializers.BooleanField(required=False, default=False)
    is_novel = serializers.BooleanField(required=False, default=False)
    is_trivial = serializers.BooleanField(required=False, default=False)
    notes = serializers.CharField(required=False, allow_blank=True, default="")


class ExpertLabelBulkSerializer(serializers.Serializer):
    labels = ExpertLabelWriteSerializer(many=True)


class ExpertLabelSerializer(serializers.Serializer):
    id = serializers.IntegerField()
    gap_id = serializers.IntegerField()
    evaluator_id = serializers.IntegerField(allow_null=True)
    relevance = serializers.IntegerField()
    is_plausible = serializers.BooleanField()
    is_novel = serializers.BooleanField()
    is_trivial = serializers.BooleanField()
    notes = serializers.CharField(allow_blank=True)
    created_at = serializers.DateTimeField()
    updated_at = serializers.DateTimeField()


class ExpertLabelListSerializer(serializers.Serializer):
    total = serializers.IntegerField()
    labels = ExpertLabelSerializer(many=True)
