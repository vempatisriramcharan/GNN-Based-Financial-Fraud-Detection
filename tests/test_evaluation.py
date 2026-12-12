"""
Unit Tests for Evaluation Metrics and Threshold Tuning
"""
import unittest
import numpy as np
from src.training.evaluation import find_optimal_threshold, compute_metrics


class TestEvaluation(unittest.TestCase):
    def test_find_optimal_threshold(self):
        y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        val_probs = np.array([0.1, 0.2, 0.15, 0.25, 0.7, 0.8, 0.85, 0.9])

        best_thresh, best_f1 = find_optimal_threshold(y_val, val_probs)
        self.assertTrue(0.25 <= best_thresh <= 0.75)
        self.assertEqual(best_f1, 1.0)

    def test_compute_metrics(self):
        y_true = np.array([0, 0, 1, 1])
        y_probs = np.array([0.1, 0.3, 0.8, 0.9])

        metrics = compute_metrics(y_true, y_probs, threshold=0.5, split_name="test")
        self.assertEqual(metrics["auc_roc"], 1.0)
        self.assertEqual(metrics["pr_auc"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)
        self.assertEqual(metrics["confusion_matrix"]["true_positive"], 2)
        self.assertEqual(metrics["confusion_matrix"]["true_negative"], 2)


if __name__ == "__main__":
    unittest.main()
