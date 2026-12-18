
"""Tests for group-aware Extra Trees hyperparameter tuning."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.model_selection import GroupKFold

from ml.models import tune_uk_extra_trees as tuning


class ExtraTreesTuningTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.temp_path = Path(self.temp_dir.name)

        self.split_path = self.temp_path / "splits.csv"
        self.feature_path = self.temp_path / "features.csv"
        self.target_path = self.temp_path / "targets.csv"

        self.splits = pd.DataFrame({
            "row_id": [1, 2, 3, 4],
            "group_id": ["g1", "g2", "g3", "g4"],
            "split": ["train", "train", "validation", "test"],
        })

        self.features = pd.DataFrame({
            "row_id": [1, 2, 3, 4],
        })

        for column in tuning.MODEL_FEATURES:
            if column in tuning.CATEGORICAL_FEATURES:
                self.features[column] = [
                    "Audi", "BMW", "Ford", "Toyota"
                ]
            else:
                self.features[column] = [
                    1.0, 2.0, 3.0, 4.0
                ]

        self.targets = pd.DataFrame({
            "row_id": [1, 2, 3, 4],
            "price": [10000.0, 20000.0, 15000.0, 12000.0],
        })

        self.write_files()

        self.patches = [
            patch.object(tuning, "SPLIT_PATH", self.split_path),
            patch.object(tuning, "FEATURE_PATH", self.feature_path),
            patch.object(tuning, "TARGET_PATH", self.target_path),
        ]

        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_files(self):
        self.splits.to_csv(self.split_path, index=False)
        self.features.to_csv(self.feature_path, index=False)
        self.targets.to_csv(self.target_path, index=False)

    def test_loads_training_records_only(self):
        data = tuning.load_training_data()

        self.assertEqual(len(data), 2)
        self.assertEqual(set(data["row_id"]), {1, 2})
        self.assertNotIn(3, set(data["row_id"]))
        self.assertNotIn(4, set(data["row_id"]))

    def test_missing_feature_record_is_rejected(self):
        self.features = self.features[
            self.features["row_id"] != 2
        ]
        self.write_files()

        with self.assertRaises(ValueError):
            tuning.load_training_data()

    def test_missing_target_record_is_rejected(self):
        self.targets = self.targets[
            self.targets["row_id"] != 2
        ]
        self.write_files()

        with self.assertRaises(ValueError):
            tuning.load_training_data()

    def test_duplicate_feature_ids_are_rejected(self):
        self.features = pd.concat(
            [self.features, self.features.iloc[[0]]],
            ignore_index=True,
        )
        self.write_files()

        with self.assertRaises(ValueError):
            tuning.load_training_data()

    def test_duplicate_target_ids_are_rejected(self):
        self.targets = pd.concat(
            [self.targets, self.targets.iloc[[0]]],
            ignore_index=True,
        )
        self.write_files()

        with self.assertRaises(ValueError):
            tuning.load_training_data()

    def test_missing_training_group_id_is_rejected(self):
        self.splits.loc[0, "group_id"] = None
        self.write_files()

        with self.assertRaises(ValueError):
            tuning.load_training_data()

    def test_invalid_training_price_is_rejected(self):
        self.targets.loc[
            self.targets["row_id"] == 1, "price"
        ] = 0
        self.write_files()

        with self.assertRaises(ValueError):
            tuning.load_training_data()

    def test_group_kfold_keeps_groups_separate(self):
        groups = pd.Series([
            "a", "a", "b", "b", "c", "c",
            "d", "d", "e", "e", "f", "f",
        ])

        features = pd.DataFrame({
            "value": range(len(groups))
        })

        cv = GroupKFold(n_splits=3)

        for train_idx, validation_idx in cv.split(
            features, groups=groups
        ):
            train_groups = set(groups.iloc[train_idx])
            validation_groups = set(
                groups.iloc[validation_idx]
            )

            self.assertTrue(
                train_groups.isdisjoint(validation_groups)
            )


if __name__ == "__main__":
    unittest.main()
