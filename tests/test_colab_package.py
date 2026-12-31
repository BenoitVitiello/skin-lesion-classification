import hashlib
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.package_colab import (
    CODE_ARCHIVE,
    DATA_ARCHIVE,
    MANIFEST_NAME,
    REQUIRED_ROOT_FILES,
    SOURCE_RUN_FILES,
    collect_code_files,
    collect_data_files,
    parse_args,
    validate_local_file,
    write_archive,
)


class ColabPackageTests(unittest.TestCase):
    def _data(self, root):
        data = root / "data"
        for folder in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
            (data / folder).mkdir(parents=True)
        (data / "HAM10000_metadata.csv").write_text(
            "image_id,lesion_id\nISIC_001,lesion-1\nISIC_002,lesion-2\n", encoding="utf-8"
        )
        (data / "HAM10000_images_part_1" / "ISIC_001.jpg").write_bytes(b"jpeg-first")
        (data / "HAM10000_images_part_2" / "ISIC_002.jpg").write_bytes(b"jpeg-second")
        (data / "hmnist_28_28_RGB.csv").write_text("not-exported", encoding="utf-8")
        return data

    def _code(self, root):
        for folder in ("src", "scripts", "tests"):
            (root / folder).mkdir()
            (root / folder / "example.py").write_text("print('example')\n", encoding="utf-8")
        for name in REQUIRED_ROOT_FILES:
            (root / name).write_text(f"fixture {name}\n", encoding="utf-8")
        run = root / "results" / "source"
        for name in SOURCE_RUN_FILES:
            path = run / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"exact bytes {name}\r\n".encode())
        return run

    def test_code_allowlist_excludes_notebook_caches_results_and_secrets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            run = self._code(root)
            (root / "src" / "__pycache__").mkdir()
            (root / "src" / "__pycache__" / "cached.py").write_text("cache")
            (root / "src" / "secrets.py").write_text("secret")
            (root / "src" / ".env").write_text("SECRET=x")
            (root / "notebooks").mkdir()
            (root / "notebooks" / "colab_model_comparison.ipynb").write_text("{}")
            (run / "predictions_test.csv").write_text("excluded")
            entries = collect_code_files(root, run)
            names = {name for _, name in entries}
            self.assertIn("src/example.py", names)
            self.assertTrue({f"source_run/{name}" for name in SOURCE_RUN_FILES}.issubset(names))
            self.assertFalse(any("cache" in name or "secret" in name or "notebooks" in name for name in names))
            self.assertFalse(any(name.endswith("predictions_test.csv") for name in names))

    def test_source_artifacts_are_byte_identical_and_hashes_cover_every_member(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            run = self._code(root)
            entries = collect_code_files(root, run)
            output = root / "export"
            record = write_archive(output, CODE_ARCHIVE, entries)
            archive_path = output / CODE_ARCHIVE
            self.assertEqual(record["sha256"], hashlib.sha256(archive_path.read_bytes()).hexdigest())
            with zipfile.ZipFile(archive_path) as archive:
                by_path = {item["path"]: item for item in record["files"]}
                self.assertEqual(set(by_path), set(archive.namelist()))
                for source, name in entries:
                    self.assertEqual(archive.read(name), source.read_bytes())
                    self.assertEqual(by_path[name]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_data_allowlist_requires_exact_image_identifiers(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self._data(Path(temporary).resolve())
            self.assertEqual(len(collect_data_files(data)), 3)
            (data / "HAM10000_images_part_1" / "ISIC_003.jpg").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "1 extra"):
                collect_data_files(data)

    def test_missing_and_duplicate_image_identifiers_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self._data(Path(temporary).resolve())
            image = data / "HAM10000_images_part_1" / "ISIC_001.jpg"
            image.unlink()
            with self.assertRaisesRegex(ValueError, "1 missing"):
                collect_data_files(data)
            image.write_bytes(b"restored")
            (data / "HAM10000_images_part_2" / image.name).write_bytes(b"duplicate")
            with self.assertRaisesRegex(ValueError, "Duplicate JPEG"):
                collect_data_files(data)

    def test_duplicate_metadata_identifiers_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self._data(Path(temporary).resolve())
            (data / "HAM10000_metadata.csv").write_text("image_id\nISIC_001\nISIC_001\n")
            with self.assertRaisesRegex(ValueError, "Duplicate image_id"):
                collect_data_files(data)

    def test_symlinks_in_source_files_or_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            run = self._code(root)
            (root / "src" / "linked.py").symlink_to(root / "src" / "example.py")
            with self.assertRaisesRegex(ValueError, "Symlinks"):
                collect_code_files(root, run)
            (root / "src" / "linked.py").unlink()
            (root / "scripts" / "linked").symlink_to(root / "src", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Symlinks"):
                collect_code_files(root, run)

    def test_dataless_sources_fail_before_the_file_is_opened(self):
        info = SimpleNamespace(st_mode=stat.S_IFREG, st_flags=getattr(stat, "SF_DATALESS", 0x40000000))
        with patch("scripts.package_colab._reject_symlink_path"), patch.object(Path, "stat", return_value=info):
            with self.assertRaisesRegex(OSError, "dataless"):
                validate_local_file(Path("offline.jpg"))

    def test_exports_are_not_overwritten_and_manifest_can_append_code_after_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            data = self._data(root)
            run = self._code(root)
            output = root / "export"
            data_record = write_archive(output, DATA_ARCHIVE, collect_data_files(data))
            previous_archive = (output / DATA_ARCHIVE).read_bytes()
            write_archive(output, CODE_ARCHIVE, collect_code_files(root, run))
            manifest = json.loads((output / MANIFEST_NAME).read_text())
            self.assertEqual(manifest["archives"][DATA_ARCHIVE], data_record)
            self.assertEqual(set(manifest["archives"]), {CODE_ARCHIVE, DATA_ARCHIVE})
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                write_archive(output, DATA_ARCHIVE, collect_data_files(data))
            self.assertEqual((output / DATA_ARCHIVE).read_bytes(), previous_archive)

    def test_output_symlink_is_rejected_and_data_export_is_opt_in(self):
        args = parse_args([])
        self.assertFalse(args.include_data)
        self.assertFalse(args.data_only)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            data = self._data(root)
            (root / "output").symlink_to(data, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "Symlinks"):
                write_archive(root / "output", DATA_ARCHIVE, collect_data_files(data))

    def test_archive_members_cannot_escape_extraction_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source = root / "file.txt"
            source.write_text("data")
            with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
                write_archive(root / "output", CODE_ARCHIVE, [(source, "../escape.py")])

    def test_insufficient_disk_space_fails_without_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            data = self._data(root)
            with patch("scripts.package_colab.shutil.disk_usage", return_value=SimpleNamespace(free=1)):
                with self.assertRaisesRegex(OSError, "Insufficient free space"):
                    write_archive(root / "output", DATA_ARCHIVE, collect_data_files(data))
            self.assertFalse((root / "output" / DATA_ARCHIVE).exists())


if __name__ == "__main__":
    unittest.main()
