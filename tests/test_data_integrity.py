import tempfile
import unittest
from pathlib import Path


from scripts.audit_data_integrity import _hash_duplicate_report, _manifest_consistency_report
from src.loader import load_ham10000_metadata, load_split_manifest


class DataIntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = self.root / "HAM10000_images_part_1"
        self.folder.mkdir()
        for name in ("a", "b", "c"):
            (self.folder / f"{name}.jpg").write_bytes(name.encode())
        (self.root / "HAM10000_metadata.csv").write_text(
            "image_id,lesion_id,dx,age,sex,localization\n"
            "a,one,nv,30,female,back\nb,two,mel,40,male,back\nc,three,bkl,50,male,face\n"
        )
        self.metadata = load_ham10000_metadata(self.root)
        self.manifest = self.metadata.assign(split=["train", "val", "test"])

    def test_hash_check_detects_reused_path_and_identical_copy(self):
        self.manifest.loc[2, "image_path"] = self.manifest.loc[0, "image_path"]
        self.assertEqual(_hash_duplicate_report(self.manifest)["cross_split_duplicate_groups"], 1)
        self.assertFalse(_manifest_consistency_report(self.metadata, self.manifest)["passed"])
        self.manifest.loc[2, "image_path"] = str(self.folder / "c.jpg")
        (self.folder / "c.jpg").write_bytes(b"a")
        self.assertEqual(_hash_duplicate_report(self.manifest)["cross_split_duplicate_groups"], 1)
        self.manifest.loc[2, "split"] = "train"
        report = _hash_duplicate_report(self.manifest)
        self.assertEqual(report["duplicate_hash_groups"], 1)
        self.assertEqual(report["cross_split_duplicate_groups"], 0)

    def test_metadata_is_checked_by_image_id(self):
        self.assertTrue(_manifest_consistency_report(self.metadata, self.manifest.iloc[::-1])["passed"])
        for column in ("lesion_id", "label", "dx", "image_path", "age", "sex"):
            with self.subTest(column=column):
                changed = self.manifest.copy()
                changed.loc[0, column] = self.manifest.loc[1, column]
                self.assertFalse(_manifest_consistency_report(self.metadata, changed)["passed"])

    def test_duplicate_image_in_another_folder_is_rejected(self):
        second = self.root / "HAM10000_images_part_2"
        second.mkdir()
        (second / "a.jpg").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Duplicate image ID"):
            load_ham10000_metadata(self.root)

    def test_invalid_or_empty_partition_is_rejected(self):
        path = self.root / "splits.csv"
        for split in ("typo", "train", None):
            with self.subTest(split=split):
                self.manifest.loc[2, "split"] = split
                self.manifest.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "partitions"):
                    load_split_manifest(path)
