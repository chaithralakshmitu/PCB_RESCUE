import unittest

from ml.pipeline.evaluation_metrics import calculate_evaluation_metrics


class EvaluationMetricsTest(unittest.TestCase):

    def test_perfect_match(self):
        metrics = calculate_evaluation_metrics(10, 10, 10)

        self.assertEqual(metrics["true_positive"], 10)
        self.assertEqual(metrics["false_positive"], 0)
        self.assertEqual(metrics["false_negative"], 0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)

    def test_false_positive_and_false_negative(self):
        metrics = calculate_evaluation_metrics(10, 12, 8)

        self.assertEqual(metrics["true_positive"], 8)
        self.assertEqual(metrics["false_positive"], 4)
        self.assertEqual(metrics["false_negative"], 2)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 0.8)
        self.assertAlmostEqual(metrics["accuracy"], 8 / 14)
        self.assertAlmostEqual(metrics["f1_score"], 0.7272727272727273)

    def test_empty_inputs(self):
        metrics = calculate_evaluation_metrics(0, 0, 0)

        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["f1_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
