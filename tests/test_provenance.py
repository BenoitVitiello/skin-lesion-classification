import tempfile
import unittest
from pathlib import Path

from src.provenance import (
    build_inference_protocol,
    fingerprint_payload,
    protocol_matches,
    sha256_file,
)


class ProvenanceTests(unittest.TestCase):
    def test_payload_fingerprint_is_independent_of_dictionary_order(self):
        self.assertEqual(
            fingerprint_payload({"a": 1, "b": 2}),
            fingerprint_payload({"b": 2, "a": 1}),
        )

    def test_file_hash_changes_with_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact.bin"
            path.write_bytes(b"first")
            first = sha256_file(path)
            path.write_bytes(b"second")
            self.assertNotEqual(first, sha256_file(path))

    def test_protocol_fingerprint_covers_models_tta_classes_and_preprocessor(self):
        records = [
            {"name": "a.keras", "sha256": "a" * 64},
            {"name": "b.keras", "sha256": "b" * 64},
        ]
        common = {
            "model_records": records,
            "image_size": 160,
            "resize_mode": "pad",
            "use_tabular": True,
            "class_to_index": {"benign": 0, "malignant": 1},
            "tabular_preprocessor_sha256": "c" * 64,
        }
        first = build_inference_protocol(
            **common,
            tta_rounds=2,
        )
        same = build_inference_protocol(
            **common,
            tta_rounds=2,
        )
        changed = build_inference_protocol(
            **common,
            tta_rounds=3,
        )
        changed_preprocessor = build_inference_protocol(
            **{**common, "tabular_preprocessor_sha256": "d" * 64},
            tta_rounds=2,
        )
        self.assertTrue(protocol_matches(first, same))
        self.assertFalse(protocol_matches(first, changed))
        self.assertFalse(protocol_matches(first, changed_preprocessor))


if __name__ == "__main__":
    unittest.main()
