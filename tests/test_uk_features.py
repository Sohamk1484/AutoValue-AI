import unittest

import pandas as pd

from ml.features.build_uk_features import (
    REFERENCE_YEAR,
    build_features,
    group_identifier,
)


class UKFeatureTests(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "brand": ["BMW", "BMW"],
            "model": ["3 Series", "3 Series"],
            "year": [2018, 2018],
            "price": [20000, 21000],
            "transmission": ["Automatic", "Automatic"],
            "mileage": [30000, 30000],
            "fuel_type": ["Diesel", "Diesel"],
            "engine_size": [2.0, 2.0],
            "tax": [150.0, 150.0],
            "mpg": [55.0, 55.0],
            "market": ["UK", "UK"],
            "currency": ["GBP", "GBP"],
            "source_file": ["bmw.csv", "bmw.csv"],
        })

    def test_vehicle_age_uses_reference_year(self):
        features, _, _, _ = build_features(self.data)
        self.assertEqual(
            features.loc[0, "vehicle_age"],
            REFERENCE_YEAR - 2018,
        )

    def test_price_is_not_a_feature(self):
        features, targets, _, _ = build_features(self.data)
        self.assertNotIn("price", features.columns)
        self.assertIn("price", targets.columns)

    def test_provenance_is_separate(self):
        features, _, _, provenance = build_features(self.data)
        self.assertNotIn("source_file", features.columns)
        self.assertIn("source_file", provenance.columns)

    def test_group_id_does_not_use_price(self):
        first = group_identifier(self.data.iloc[0])
        second = group_identifier(self.data.iloc[1])
        self.assertEqual(first, second)

    def test_group_id_ignores_tax_and_mpg(self):
        first = self.data.iloc[0].copy()
        second = first.copy()
        second["tax"] = float("nan")
        second["mpg"] = float("nan")
        self.assertEqual(
            group_identifier(first),
            group_identifier(second),
        )

    def test_missing_tax_and_mpg_are_preserved(self):
        data = self.data.copy()
        data.loc[0, "tax"] = float("nan")
        data.loc[0, "mpg"] = float("nan")

        features, _, _, _ = build_features(data)
        self.assertTrue(pd.isna(features.loc[0, "tax"]))
        self.assertTrue(pd.isna(features.loc[0, "mpg"]))

    def test_zero_engine_size_is_preserved(self):
        data = self.data.copy()
        data.loc[0, "engine_size"] = 0.0

        features, _, _, _ = build_features(data)
        self.assertEqual(features.loc[0, "engine_size"], 0.0)


if __name__ == "__main__":
    unittest.main()
