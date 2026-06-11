from django.test import TestCase

from evaluation.models import EvaluationRun
from evaluation.services import aggregate_labels, evaluate_job

from ._factories import label_gap, make_gap, make_job, make_user


class EvaluateJobNoLabelsTests(TestCase):
    def setUp(self):
        self.job = make_job()
        make_gap(self.job, rarity=0.9, support=1, feasibility=0.8)
        make_gap(self.job, rarity=0.2, support=5, feasibility=0.3)

    def test_descriptive_present_quality_empty(self):
        result = evaluate_job(self.job, persist=False)
        self.assertEqual(result["coverage"]["labeled_gaps"], 0)
        self.assertEqual(result["quality"], {})
        self.assertIn("no expert labels", result["quality_note"])
        # Divergence of each baseline from the full system is still reported.
        self.assertIn("retrieval_only", result["descriptive"])
        self.assertIsNotNone(
            result["descriptive"]["retrieval_only"]["spearman_vs_full"]
        )

    def test_single_agent_is_deferred_not_dropped(self):
        result = evaluate_job(self.job, persist=False)
        self.assertIn("single_agent", result["deferred_strategies"])

    def test_persist_creates_run(self):
        result = evaluate_job(self.job, persist=True)
        self.assertIn("evaluation_run_id", result)
        run = EvaluationRun.objects.get(id=result["evaluation_run_id"])
        self.assertEqual(run.total_gaps, 2)
        self.assertEqual(run.labeled_gaps, 0)


class EvaluateJobWithLabelsTests(TestCase):
    def setUp(self):
        self.job = make_job()
        # Build gaps whose feasibility-driven full-system order matches expert
        # relevance, so the full system should correlate positively.
        self.high = make_gap(self.job, rarity=0.9, support=5, feasibility=0.9)
        self.mid = make_gap(self.job, rarity=0.5, support=3, feasibility=0.5)
        self.low = make_gap(self.job, rarity=0.1, support=1, feasibility=0.1)
        label_gap(self.high, relevance=5)
        label_gap(self.mid, relevance=3)
        label_gap(self.low, relevance=1, plausible=False, trivial=True)

    def test_quality_computed(self):
        result = evaluate_job(self.job, k_values=(2,), persist=False)
        self.assertEqual(result["coverage"]["labeled_gaps"], 3)
        # high (rel 5) is relevant; low is trivial+rel1 so excluded.
        self.assertEqual(result["coverage"]["relevant_gaps"], 1)
        full = result["quality"]["full_system"]
        self.assertAlmostEqual(full["spearman"], 1.0)
        self.assertAlmostEqual(full["precision_at"]["2"], 0.5)
        self.assertAlmostEqual(full["recall_at"]["2"], 1.0)
        self.assertAlmostEqual(full["map"], 1.0)
        self.assertIsNotNone(full["ndcg_at"]["2"])

    def test_multi_evaluator_aggregation(self):
        e2 = make_user("e2")
        # second evaluator rates 'mid' higher; mean should be (3+5)/2 = 4.
        label_gap(self.mid, relevance=5, evaluator=e2)
        labels = aggregate_labels(self.job)
        self.assertEqual(labels["__evaluators__"], 1)  # only e2 has an id set
        self.assertAlmostEqual(labels[self.mid.id]["relevance"], 4.0)
        self.assertEqual(labels[self.mid.id]["n_labels"], 2)
