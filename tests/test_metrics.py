import unittest

import numpy as np

from src.metrics import (
    CANONICAL_SCORE_NAME,
    apply_inference_scales,
    apply_temperature,
    compute_binary_malignant_scores,
    compute_calibration_metrics,
    compute_classification_scores,
    normalize_score_name,
    tune_inference_scales,
)


class MetricsTests(unittest.TestCase):
    def test_legacy_score_names_normalize_to_canonical_names(self):
        self.assertEqual(normalize_score_name("clinical_score"), CANONICAL_SCORE_NAME)
        self.assertEqual(
            normalize_score_name("tuned_clinical_score"),
            f"tuned_{CANONICAL_SCORE_NAME}",
        )

    def test_selection_score_has_expected_weighting(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 2, 2, 0])
        scores = compute_classification_scores(
            y_true,
            y_pred,
            malignant_indices=(1,),
            num_classes=3,
        )
        self.assertAlmostEqual(scores["macro_f1"], 0.5)
        self.assertAlmostEqual(scores["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(scores["malignant_class_recall"], 0.5)
        self.assertAlmostEqual(scores[CANONICAL_SCORE_NAME], 0.5)
        self.assertNotIn("clinical_score", scores)

    def test_multiclass_malignant_recall_is_not_binary_sensitivity(self):
        y_true = np.array([1, 2])
        y_pred = np.array([2, 0])
        multiclass = compute_classification_scores(
            y_true,
            y_pred,
            malignant_indices=(1, 2),
            num_classes=3,
        )
        binary = compute_binary_malignant_scores(y_true, y_pred, malignant_indices=(1, 2))
        self.assertEqual(multiclass["malignant_class_recall"], 0.0)
        self.assertEqual(binary["malignant_sensitivity"], 0.5)

    def test_probability_postprocessing_stays_normalized(self):
        probabilities = np.array([[0.8, 0.2], [0.3, 0.7]], dtype=np.float32)
        scaled = apply_inference_scales(probabilities, np.array([0.5, 2.0]))
        calibrated = apply_temperature(scaled, 0.8)
        np.testing.assert_allclose(scaled.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-6)

    def test_calibration_metrics_are_finite(self):
        y_true = np.array([0, 1, 1, 0])
        probabilities = np.array(
            [[0.8, 0.2], [0.1, 0.9], [0.4, 0.6], [0.7, 0.3]],
            dtype=np.float32,
        )
        metrics = compute_calibration_metrics(y_true, probabilities, num_classes=2, n_bins=4)
        for key in ["nll", "brier", "ece", "mce", "mean_confidence"]:
            self.assertTrue(np.isfinite(metrics[key]))

    def test_tuning_accepts_legacy_objective_but_emits_canonical_name(self):
        y_true = np.array([0, 1, 0, 1])
        probabilities = np.array(
            [[0.8, 0.2], [0.6, 0.4], [0.7, 0.3], [0.55, 0.45]],
            dtype=np.float32,
        )
        result = tune_inference_scales(
            y_true,
            probabilities,
            num_classes=2,
            malignant_indices=(1,),
            objective="clinical_score",
            rounds=1,
        )
        self.assertEqual(result["objective"], CANONICAL_SCORE_NAME)
        self.assertNotIn("clinical_score", result["tuned_metrics"])


if __name__ == "__main__":
    unittest.main()

