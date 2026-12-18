"""Tests for tuned Extra Trees brand-level evaluation."""

import unittest

import numpy as np
import pandas as pd

from ml.models.evaluate_uk_tuned_extra_trees_by_brand import (
    summarize_by_brand,
)


class TunedExtraTreesBrandTests(unittest.TestCase):

    def setUp(self):
        self.validation = pd.DataFrame({
            "brand": ["Audi", "Audi", "BMW"],
            "price": [100.0, 200.0, 100.0],
        })

        self.predictions = np.array([110.0, 180.0, 90.0])

    def test_brand_and_overall_metrics_are_calculated(self):
        results, overall = summarize_by_brand(
            self.validation,
            self.predictions,
        )

        self.assertEqual(len(results), 2)

        audi = results[results["brand"] == "Audi"].iloc[0]

        self.assertEqual(audi["records"], 2)
        self.assertAlmostEqual(audi["actual_median_gbp"], 150.0)
        self.assertAlmostEqual(audi["MAE_gbp"], 15.0)
        self.assertAlmostEqual(audi["mean_error_gbp"], -5.0)
        self.assertAlmostEqual(audi["MdAPE_percent"], 10.0)

        self.assertEqual(overall["records"], 3)
        self.assertAlmostEqual(overall["MAE_gbp"], 40.0 / 3.0)
        self.assertAlmostEqual(overall["MdAPE_percent"], 10.0)

    def test_single_record_brand_has_undefined_r2(self):
        results, _ = summarize_by_brand(
            self.validation,
            self.predictions,
        )

        bmw = results[results["brand"] == "BMW"].iloc[0]

        self.assertTrue(np.isnan(bmw["R2"]))

    def test_prediction_length_must_match(self):
        with self.assertRaises(ValueError):
            summarize_by_brand(
                self.validation,
                [100.0],
            )

    def test_non_finite_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize_by_brand(
                self.validation,
                [100.0, np.nan, 90.0],
            )

    def test_infinite_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize_by_brand(
                self.validation,
                [100.0, 180.0, np.inf],
            )

    def test_zero_actual_prices_are_rejected(self):
        invalid = self.validation.copy()
        invalid.loc[0, "price"] = 0.0

        with self.assertRaises(ValueError):
            summarize_by_brand(invalid, self.predictions)

    def test_non_finite_actual_prices_are_rejected(self):
        invalid = self.validation.copy()
        invalid.loc[0, "price"] = np.nan

        with self.assertRaises(ValueError):
            summarize_by_brand(invalid, self.predictions)

    def test_missing_brand_is_rejected(self):
        invalid = self.validation.copy()
        invalid.loc[0, "brand"] = None

        with self.assertRaises(ValueError):
            summarize_by_brand(invalid, self.predictions)


if __name__ == "__main__":
    unittest.main()
