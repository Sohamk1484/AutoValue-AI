
"""Tests for UK prediction error analysis."""

import unittest

import numpy as np
import pandas as pd

from ml.models.analyze_uk_prediction_errors import (
    build_prediction_results,
    calculate_error_summary,
)


class PredictionErrorAnalysisTests(unittest.TestCase):

    def setUp(self):
        self.validation = pd.DataFrame({
            "row_id": [1, 2, 3],
            "brand": ["Ford", "BMW", "Audi"],
            "model": ["Focus", "3 Series", "A3"],
            "vehicle_age": [1, 4, 7],
            "mileage": [5000, 20000, 45000],
            "fuel_type": ["Petrol", "Diesel", "Petrol"],
            "transmission": ["Manual", "Automatic", "Manual"],
            "price": [10000.0, 20000.0, 15000.0],
        })

    def test_build_prediction_results_calculates_errors(self):
        predictions = [11000.0, 18000.0, 15000.0]

        results = build_prediction_results(
            self.validation,
            predictions,
        )

        self.assertEqual(len(results), 3)

        self.assertEqual(
            results["error_gbp"].tolist(),
            [1000.0, -2000.0, 0.0],
        )

        self.assertEqual(
            results["absolute_error_gbp"].tolist(),
            [1000.0, 2000.0, 0.0],
        )

    def test_build_prediction_results_calculates_percentage_errors(self):
        predictions = [11000.0, 18000.0, 15000.0]

        results = build_prediction_results(
            self.validation,
            predictions,
        )

        expected = [10.0, 10.0, 0.0]

        np.testing.assert_allclose(
            results["absolute_percentage_error"],
            expected,
        )

    def test_build_prediction_results_assigns_price_ranges(self):
        results = build_prediction_results(
            self.validation,
            [10000.0, 20000.0, 15000.0],
        )

        self.assertEqual(
            results["price_range"].astype(str).tolist(),
            [
                "£10,000–£15,000",
                "£20,000–£30,000",
                "£15,000–£20,000",
            ],
        )

    def test_build_prediction_results_assigns_age_ranges(self):
        results = build_prediction_results(
            self.validation,
            [10000.0, 20000.0, 15000.0],
        )

        self.assertEqual(
            results["age_range"].astype(str).tolist(),
            [
                "0–2 years",
                "3–5 years",
                "6–8 years",
            ],
        )

    def test_build_prediction_results_assigns_mileage_ranges(self):
        results = build_prediction_results(
            self.validation,
            [10000.0, 20000.0, 15000.0],
        )

        self.assertEqual(
            results["mileage_range"].astype(str).tolist(),
            [
                "Under 10,000",
                "10,000–30,000",
                "30,000–60,000",
            ],
        )

    def test_mileage_range_boundaries(self):
        validation = pd.concat(
            [self.validation] * 3,
            ignore_index=True,
        ).iloc[:8].copy()

        validation["mileage"] = [
            9999,
            10000,
            29999,
            30000,
            59999,
            60000,
            99999,
            100000,
        ]

        results = build_prediction_results(
            validation,
            [10000.0] * len(validation),
        )

        self.assertEqual(
            results["mileage_range"].astype(str).tolist(),
            [
                "Under 10,000",
                "10,000–30,000",
                "10,000–30,000",
                "30,000–60,000",
                "30,000–60,000",
                "60,000–100,000",
                "60,000–100,000",
                "Above 100,000",
            ],
        )

    def test_error_summary_calculates_metrics(self):
        data = pd.DataFrame({
            "category": ["A", "A"],
            "price": [100.0, 200.0],
            "predicted_price": [110.0, 180.0],
        })

        summary = calculate_error_summary(data, "category")

        self.assertEqual(len(summary), 1)
        self.assertEqual(summary.loc[0, "records"], 2)

        self.assertEqual(
            summary.loc[0, "actual_median_gbp"],
            150.0,
        )

        self.assertEqual(
            summary.loc[0, "MAE_gbp"],
            15.0,
        )

        self.assertAlmostEqual(
            summary.loc[0, "RMSE_gbp"],
            np.sqrt(250.0),
        )

        self.assertEqual(
            summary.loc[0, "mean_error_gbp"],
            -5.0,
        )

        self.assertEqual(
            summary.loc[0, "median_absolute_error_gbp"],
            15.0,
        )

        self.assertAlmostEqual(
            summary.loc[0, "MdAPE_percent"],
            10.0,
        )

    def test_mismatched_prediction_count_is_rejected(self):
        with self.assertRaises(ValueError):
            build_prediction_results(
                self.validation,
                [10000.0, 20000.0],
            )

    def test_non_finite_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            build_prediction_results(
                self.validation,
                [10000.0, np.nan, 15000.0],
            )

    def test_non_finite_actual_prices_are_rejected(self):
        invalid_data = self.validation.copy()
        invalid_data.loc[0, "price"] = np.inf

        with self.assertRaises(ValueError):
            build_prediction_results(
                invalid_data,
                [10000.0, 20000.0, 15000.0],
            )

    def test_zero_or_negative_actual_prices_are_rejected(self):
        for invalid_price in [0.0, -100.0]:
            invalid_data = self.validation.copy()
            invalid_data.loc[0, "price"] = invalid_price

            with self.subTest(price=invalid_price):
                with self.assertRaises(ValueError):
                    build_prediction_results(
                        invalid_data,
                        [10000.0, 20000.0, 15000.0],
                    )


if __name__ == "__main__":
    unittest.main()
