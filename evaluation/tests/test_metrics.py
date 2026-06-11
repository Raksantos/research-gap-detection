import math

from django.test import SimpleTestCase

from evaluation import metrics


class SpearmanTests(SimpleTestCase):
    def test_perfect_positive(self):
        rho, p = metrics.spearman([1, 2, 3, 4], [10, 20, 30, 40])
        self.assertAlmostEqual(rho, 1.0)
        self.assertIsNotNone(p)

    def test_perfect_negative(self):
        rho, _ = metrics.spearman([1, 2, 3, 4], [40, 30, 20, 10])
        self.assertAlmostEqual(rho, -1.0)

    def test_tie_corrected(self):
        # With ties the textbook 1 - 6*sum(d^2)/n(n^2-1) formula is wrong;
        # scipy uses the average-rank Pearson definition. Known value below.
        rho, _ = metrics.spearman([1, 1, 2, 3], [1, 2, 2, 3])
        # Ranks x -> [1.5, 1.5, 3, 4]; y -> [1, 2.5, 2.5, 4]; Pearson of those
        # is cov/var = 3.75/4.5 = 0.8333 (the naive tie-blind formula gives 0.8).
        self.assertAlmostEqual(rho, 0.8333333333333335, places=6)

    def test_constant_input_returns_none(self):
        rho, p = metrics.spearman([1, 1, 1, 1], [1, 2, 3, 4])
        self.assertIsNone(rho)
        self.assertIsNone(p)

    def test_too_few_points(self):
        self.assertEqual(metrics.spearman([1], [2]), (None, None))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            metrics.spearman([1, 2], [1])


class KendallTests(SimpleTestCase):
    def test_perfect_positive(self):
        tau, _ = metrics.kendall_tau([1, 2, 3], [5, 6, 7])
        self.assertAlmostEqual(tau, 1.0)

    def test_tie_corrected_taub(self):
        # tau-b handles the tie in x; result is a known fraction, not nan.
        tau, _ = metrics.kendall_tau([1, 1, 2, 3], [1, 2, 2, 3])
        self.assertIsNotNone(tau)
        self.assertTrue(0 < tau < 1)

    def test_constant_returns_none(self):
        self.assertEqual(metrics.kendall_tau([2, 2, 2], [1, 2, 3]), (None, None))


class PrecisionRecallTests(SimpleTestCase):
    def test_precision_at_k(self):
        ranked = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}
        self.assertAlmostEqual(metrics.precision_at_k(ranked, relevant, 2), 0.5)
        self.assertAlmostEqual(metrics.precision_at_k(ranked, relevant, 4), 0.5)

    def test_precision_short_ranking_divides_by_available(self):
        # Only 2 items but k=5: divide by 2, not 5.
        self.assertAlmostEqual(metrics.precision_at_k([1, 2], {1}, 5), 0.5)

    def test_recall_at_k(self):
        ranked = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}
        self.assertAlmostEqual(metrics.recall_at_k(ranked, relevant, 3), 2 / 3)
        self.assertAlmostEqual(metrics.recall_at_k(ranked, relevant, 5), 1.0)

    def test_empty_relevant_returns_none(self):
        self.assertIsNone(metrics.precision_at_k([1, 2], set(), 2))
        self.assertIsNone(metrics.recall_at_k([1, 2], set(), 2))


class AveragePrecisionTests(SimpleTestCase):
    def test_known_value(self):
        # Relevant at positions 1 and 3: AP = (1/1 + 2/3) / 2.
        ranked = [1, 2, 3, 4]
        ap = metrics.average_precision(ranked, {1, 3})
        self.assertAlmostEqual(ap, (1.0 + 2 / 3) / 2)

    def test_all_relevant_first(self):
        self.assertAlmostEqual(metrics.average_precision([1, 2, 3], {1, 2}), 1.0)

    def test_empty_relevant_returns_none(self):
        self.assertIsNone(metrics.average_precision([1, 2], set()))


class NdcgTests(SimpleTestCase):
    def test_ideal_order_is_one(self):
        gains = {1: 3.0, 2: 2.0, 3: 1.0}
        self.assertAlmostEqual(metrics.ndcg_at_k([1, 2, 3], gains, 3), 1.0)

    def test_reversed_order_below_one(self):
        gains = {1: 3.0, 2: 2.0, 3: 1.0}
        value = metrics.ndcg_at_k([3, 2, 1], gains, 3)
        self.assertLess(value, 1.0)
        self.assertGreater(value, 0.0)

    def test_known_value(self):
        gains = {1: 3.0, 2: 2.0, 3: 1.0}
        # DCG([3,1,2]) with discounts log2(2),log2(3),log2(4):
        dcg = 1.0 / math.log2(2) + 3.0 / math.log2(3) + 2.0 / math.log2(4)
        idcg = 3.0 / math.log2(2) + 2.0 / math.log2(3) + 1.0 / math.log2(4)
        self.assertAlmostEqual(metrics.ndcg_at_k([3, 1, 2], gains, 3), dcg / idcg)

    def test_no_positive_gain_returns_none(self):
        self.assertIsNone(metrics.ndcg_at_k([1, 2], {1: 0.0, 2: 0.0}, 2))
