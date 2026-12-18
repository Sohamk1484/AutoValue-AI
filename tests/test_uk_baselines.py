import unittest

import numpy as np
import pandas as pd

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    build_preprocessor,
    calculate_metrics,
)


class UKBaselineTests(unittest.TestCase):

    def test_target_and_metadata_are_not_model_features(self):
        self.assertNotIn("price", MODEL_FEATURES)
        self.assertNotIn("row_id", MODEL_FEATURES)
        self.assertNotIn("group_id", MODEL_FEATURES)
        self.assertNotIn("split", MODEL_FEATURES)
        self.assertNotIn("source_file", MODEL_FEATURES)

    def test_expected_features_are_present(self):
        self.assertEqual(len(MODEL_FEATURES), 9)

    def test_metrics_are_calculated_correctly(self):
        actual = [1000, 2000, 3000]
        predicted = [1100, 1900, 3000]

        metrics = calculate_metrics(actual, predicted)

        self.assertAlmostEqual(metrics["MAE"], 200 / 3)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(20000 / 3))
        self.assertAlmostEqual(metrics["R2"], 0.99)

    def test_invalid_prediction_values_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_metrics([1000, 2000], [1000, np.nan])

    def test_preprocessor_can_fit_missing_optional_values(self):
        frame = pd.DataFrame({
            "brand": ["BMW", "Audi", "Ford"],
            "model": ["3 Series", "A3", "Focus"],
            "transmission": ["Automatic", "Manual", "Manual"],
            "fuel_type": ["Diesel", "Petrol", "Petrol"],
            "vehicle_age": [2, 3, 4],
            "mileage": [10000, 20000, 30000],
            "engine_size": [2.0, 1.5, 1.0],
            "tax": [100.0, np.nan, 150.0],
            "mpg": [55.0, np.nan, 48.0],
        })

        transformed = build_preprocessor(
            scale_numeric=True
        ).fit_transform(frame)

        self.assertEqual(transformed.shape[0], 3)


if __name__ == "__main__":
    unittest.main()
