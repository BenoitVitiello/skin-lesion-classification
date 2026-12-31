import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd


@unittest.skipUnless(os.environ.get("RUN_TENSORFLOW_TESTS") == "1", "TensorFlow opt-in tests")
class ExternalManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "external.csv"
        (self.root / "example.jpg").touch()

    def test_rejects_bad_labels_instead_of_filtering_or_truncating(self):
        from scripts.evaluate_external import load_external_manifest

        for fields in ({"dx": "other"}, {"label": -1}, {"label": 1.5}, {"label": 7}, {"label": 0, "dx": "mel"}):
            with self.subTest(fields=fields):
                pd.DataFrame([{"image_path": "example.jpg", **fields}]).to_csv(self.path, index=False)
                with self.assertRaises(ValueError):
                    load_external_manifest(self.path, None)

    def test_missing_lesion_ids_are_not_invented_and_duplicate_paths_fail(self):
        from scripts.evaluate_external import load_external_manifest

        self.path.write_text("image_path,dx\nexample.jpg,mel\n")
        frame = load_external_manifest(self.path, None)
        self.assertNotIn("lesion_id", frame)
        self.assertEqual(frame["label"].tolist(), [1])
        self.path.write_text("image_id,image_path,dx\na,example.jpg,mel\nb,./example.jpg,mel\n")
        with self.assertRaisesRegex(ValueError, "unique"):
            load_external_manifest(self.path, None)

    def test_overlap_with_internal_partitions_is_rejected(self):
        from scripts.evaluate_external import check_external_overlap

        internal = {"image_path": str(self.root / "example.jpg"), "image_id": "a", "lesion_id": "b", "patient_id": "c"}
        pd.DataFrame([internal]).to_csv(self.path, index=False)
        independent = {column: value + "_new" for column, value in internal.items()}
        self.assertEqual(set(check_external_overlap(pd.DataFrame([independent]), self.path)), set(internal))
        for column, value in internal.items():
            with self.subTest(column=column):
                frame = pd.DataFrame([{**independent, column: value}])
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    check_external_overlap(frame, self.path)
