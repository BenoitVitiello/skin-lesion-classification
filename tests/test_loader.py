import unittest

import pandas as pd

from src.loader import compute_split_integrity_report, split_by_group


class LoaderTests(unittest.TestCase):
    @staticmethod
    def _frame() -> pd.DataFrame:
        rows = []
        for group_idx in range(60):
            label = group_idx % 3
            rows.append(
                {
                    "image_id": f"image-{group_idx}",
                    "lesion_id": f"lesion-{group_idx}",
                    "patient_id": f"patient-{group_idx}",
                    "dx": str(label),
                    "label": label,
                }
            )
        return pd.DataFrame(rows)

    def test_grouped_split_is_deterministic_and_leak_free(self):
        frame = self._frame()
        first = split_by_group(frame, seed=42, group_col="lesion_id")
        second = split_by_group(frame, seed=42, group_col="lesion_id")
        for left, right in zip(first, second):
            self.assertEqual(left["image_id"].tolist(), right["image_id"].tolist())
        integrity = compute_split_integrity_report(*first)
        self.assertFalse(integrity["leakage_detected"])
        self.assertEqual(integrity["lesion_overlap"], {"train_val": 0, "train_test": 0, "val_test": 0})
        self.assertEqual(integrity["patient_overlap"], {"train_val": 0, "train_test": 0, "val_test": 0})


if __name__ == "__main__":
    unittest.main()

