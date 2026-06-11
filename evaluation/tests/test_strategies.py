from django.test import TestCase

from agents.prioritizer import priority_score
from evaluation import strategies
from gaps.models import Gap

from ._factories import make_gap, make_job


class StrategyTests(TestCase):
    def setUp(self):
        self.job = make_job()
        # high rarity, low support, high feasibility
        self.g1 = make_gap(self.job, rarity=0.9, support=1, feasibility=0.8)
        # low rarity, high support, no feasibility assessment
        self.g2 = make_gap(self.job, rarity=0.2, support=5, feasibility=None)
        # mid everything
        self.g3 = make_gap(self.job, rarity=0.5, support=3, feasibility=0.4)
        self.gaps = [self.g1, self.g2, self.g3]

    def test_full_system_matches_priority_score(self):
        scores = strategies.full_system(self.gaps)
        self.assertAlmostEqual(scores[self.g1.id], priority_score(0.8, 0.9, 1))
        self.assertAlmostEqual(scores[self.g2.id], priority_score(0.0, 0.2, 5))

    def test_retrieval_only_is_support(self):
        scores = strategies.retrieval_only(self.gaps)
        self.assertEqual(scores[self.g2.id], 5.0)
        self.assertEqual(scores[self.g1.id], 1.0)

    def test_no_feasibility_ignores_feasibility_term(self):
        scores = strategies.no_feasibility(self.gaps)
        # Two gaps with identical rarity/support but different feasibility must
        # score the same under this ablation.
        a = make_gap(self.job, rarity=0.5, support=2, feasibility=0.1)
        b = make_gap(self.job, rarity=0.5, support=2, feasibility=0.9)
        scores = strategies.no_feasibility([a, b])
        self.assertAlmostEqual(scores[a.id], scores[b.id])

    def test_no_prioritization_is_rarity(self):
        scores = strategies.no_prioritization(self.gaps)
        self.assertEqual(scores[self.g1.id], 0.9)
        self.assertEqual(scores[self.g3.id], 0.5)

    def test_strategies_do_not_mutate_priority_rank(self):
        for fn in strategies.STRATEGIES.values():
            fn(self.gaps)
        for gap in Gap.objects.filter(job=self.job):
            self.assertIsNone(gap.priority_rank)

    def test_order_from_scores_is_deterministic_with_ties(self):
        order = strategies.order_from_scores({3: 1.0, 1: 1.0, 2: 2.0})
        # 2 first (highest); ties broken by ascending id -> 1 then 3.
        self.assertEqual(order, [2, 1, 3])
