import unittest

from src.inference import (
    CURRENT_TTA_SCHEME,
    LEGACY_TTA_SCHEME,
    make_inference_protocol,
    resolve_tta_scheme,
    tta_view_names,
)


class TTAProtocolTests(unittest.TestCase):
    def _historical_arguments(self):
        return {
            "model_records": [
                {"name": "custom_cnn_best.keras", "sha256": "2116de368fe14474f13b214c6a049dd207c283a6403e20fc853f1b696ec5c6f8"},
                {"name": "epoch_022_val_tuned_sensitivity_weighted_score_0.61385.keras", "sha256": "6d80c010e36dff3e93b222ca0231bb08caedb5554bf7496831bdd7a45b046ffd"},
                {"name": "epoch_021_val_tuned_sensitivity_weighted_score_0.61074.keras", "sha256": "2b00882da3b308a6610b56c768856f705196c33fc49fe1b344ba18190b6dcfb6"},
            ],
            "tta_rounds": 6,
            "image_size": 160,
            "resize_mode": "pad",
            "use_tabular": True,
            "class_to_index": {"nv": 0, "mel": 1, "bkl": 2, "bcc": 3, "akiec": 4, "vasc": 5, "df": 6},
            "tabular_preprocessor_sha256": "5ce1237849e5027f6feb4d995c3c8fc6e952967db02fb3a54dc91833f33a0409",
        }

    def test_historical_fingerprint_is_unchanged(self):
        protocol = make_inference_protocol(**self._historical_arguments())
        self.assertEqual(protocol["schema_version"], 1)
        self.assertNotIn("tta_scheme", protocol)
        self.assertEqual(
            protocol["fingerprint"],
            "de8245607bbf53a9f09e2710f8a187ab294d5e9f9500628041edd53a36f6d608",
        )

    def test_new_protocol_binds_ordered_views_and_scheme(self):
        legacy = make_inference_protocol(**self._historical_arguments())
        current = make_inference_protocol(
            **self._historical_arguments(), tta_scheme=CURRENT_TTA_SCHEME
        )
        self.assertEqual(current["schema_version"], 2)
        self.assertEqual(current["tta_scheme"], CURRENT_TTA_SCHEME)
        self.assertEqual(len(current["tta_views"]), 7)
        self.assertEqual(len(set(current["tta_views"])), 7)
        self.assertNotEqual(legacy["fingerprint"], current["fingerprint"])

    def test_all_dihedral_views_are_unique_and_rounds_bounded(self):
        self.assertEqual(len(set(tta_view_names(7, tta_scheme=CURRENT_TTA_SCHEME))), 8)
        for rounds in (-1, 8):
            with self.assertRaisesRegex(ValueError, "views must not repeat"):
                tta_view_names(rounds, tta_scheme=CURRENT_TTA_SCHEME)
        self.assertEqual(tta_view_names(0, tta_scheme=CURRENT_TTA_SCHEME), ["identity"])

    def test_legacy_order_and_repetition_are_preserved(self):
        self.assertEqual(
            tta_view_names(8),
            ["identity", "flip_left_right", "flip_up_down", "rotate_180", "rotate_90",
             "rotate_180", "rotate_270", "flip_left_right_after_rotate_90", "flip_left_right"],
        )

    def test_automatic_resolution_preserves_saved_protocol(self):
        self.assertEqual(resolve_tta_scheme({"schema_version": 1}), LEGACY_TTA_SCHEME)
        self.assertEqual(resolve_tta_scheme(None), LEGACY_TTA_SCHEME)
        self.assertEqual(resolve_tta_scheme(None, default=CURRENT_TTA_SCHEME), CURRENT_TTA_SCHEME)
        self.assertEqual(
            resolve_tta_scheme({"schema_version": 2, "tta_scheme": CURRENT_TTA_SCHEME}),
            CURRENT_TTA_SCHEME,
        )
        self.assertEqual(
            resolve_tta_scheme({"schema_version": 1}, CURRENT_TTA_SCHEME), CURRENT_TTA_SCHEME
        )
        with self.assertRaisesRegex(ValueError, "Unsupported TTA scheme"):
            resolve_tta_scheme({"schema_version": 2})
        with self.assertRaisesRegex(ValueError, "Unsupported saved"):
            resolve_tta_scheme({"schema_version": 3})


if __name__ == "__main__":
    unittest.main()
