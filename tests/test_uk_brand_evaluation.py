import unittest

import pandas as pd

from ml.models.evaluate_uk_by_brand import summarize_by_brand


class UKBrandEvaluationTests(unittest.TestCase):

    def test_brand_metrics_are_calculated_separately(self):
        validation = pd.DataFrame({
            "brand": ["Audi", "Audi", "BMW", "BMW"],
            "price": [10000, 12000, 20000, 24000],
        })

        predictions = [11000, 11000, 22000, 22000]

        results = summarize_by_brand(validation, predictions)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            set(results["brand"]),
            {"Audi", "BMW"},
        )

        audi = results[results["brand"] == "Audi"].iloc[0]
        self.assertAlmostEqual(audi["MAE_gbp"], 1000.0)

        bmw = results[results["brand"] == "BMW"].iloc[0]
        self.assertAlmostEqual(bmw["MAE_gbp"], 2000.0)

    def test_prediction_length_must_match(self):
        validation = pd.DataFrame({
            "brand": ["Audi"],
            "price": [10000],
        })

        with self.assertRaises(ValueError):
            summarize_by_brand(validation, [9000, 9500])

    def test_non_finite_predictions_are_rejected(self):
        validation = pd.DataFrame({
            "brand": ["Audi"],
            "price": [10000],
        })

        with self.assertRaises(ValueError):
            summarize_by_brand(validation, [float("nan")])


if __name__ == "__main__":
    unittest.main()
