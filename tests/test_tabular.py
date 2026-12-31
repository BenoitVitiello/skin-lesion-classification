import unittest

import numpy as np
import pandas as pd

from src.tabular import build_tabular_preprocessor, encode_tabular_features


class TabularPreprocessingTests(unittest.TestCase):
    def test_preprocessor_is_fitted_only_from_training_rows(self):
        train = pd.DataFrame(
            {
                "age": [20.0, 40.0],
                "sex": ["female", "male"],
                "localization": ["back", "face"],
            }
        )
        validation = pd.DataFrame(
            {
                "age": [80.0, np.nan],
                "sex": ["new-category", None],
                "localization": ["new-location", None],
            }
        )

        preprocessor = build_tabular_preprocessor(train)
        encoded = encode_tabular_features(validation, preprocessor)

        self.assertEqual(preprocessor["age_mean"], 30.0)
        self.assertNotIn("new-category", preprocessor["sex_vocab"])
        self.assertNotIn("new-location", preprocessor["localization_vocab"])
        self.assertEqual(encoded.shape[0], 2)
        self.assertTrue(np.isfinite(encoded).all())
        self.assertEqual(float(encoded[1, 0]), 0.0)

    def test_missing_training_ages_fail_clearly(self):
        train = pd.DataFrame(
            {
                "age": [np.nan, np.nan],
                "sex": ["female", "male"],
                "localization": ["back", "face"],
            }
        )
        with self.assertRaisesRegex(ValueError, "finite training age"):
            build_tabular_preprocessor(train)


if __name__ == "__main__":
    unittest.main()
