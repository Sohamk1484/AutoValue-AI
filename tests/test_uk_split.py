
"""Tests for the UK group-aware train/validation/test split."""

import unittest

import pandas as pd

from ml.splitting.build_uk_split import (
    assign_group_splits,
    build_group_summary,
    validate_split,
)


class UKSplitTests(unittest.TestCase):

    def setUp(self):
        rows = []

        for brand in ("Audi", "BMW"):
            for group_number in range(40):
                for repeat in range(2):
                    rows.append({
                        "row_id": len(rows),
                        "brand": brand,
                        "price": (
                            5000
                            + group_number * 100
                            + repeat * 50
                        ),
                        "group_id": f"{brand}-{group_number}",
                    })

        self.data = pd.DataFrame(rows)
        self.features = self.data[["row_id", "brand"]].copy()
        self.targets = self.data[["row_id", "price"]].copy()
        self.groups = self.data[["row_id", "group_id"]].copy()

    def build_valid_assignments(self):
        """Build a valid group summary and its split assignments."""
        summary = build_group_summary(
            self.features,
            self.targets,
            self.groups,
        )
        return summary, assign_group_splits(summary)

    def test_all_rows_are_assigned_once(self):
        _, assignments = self.build_valid_assignments()

        result = validate_split(
            self.features,
            self.groups,
            assignments,
        )

        self.assertEqual(len(result), len(self.data))
        self.assertEqual(result["row_id"].nunique(), len(self.data))

    def test_groups_never_cross_partitions(self):
        _, assignments = self.build_valid_assignments()

        result = validate_split(
            self.features,
            self.groups,
            assignments,
        )

        counts = result.groupby("group_id")["split"].nunique()

        self.assertTrue(counts.eq(1).all())

    def test_assignments_are_deterministic(self):
        summary, first = self.build_valid_assignments()
        second = assign_group_splits(summary)

        pd.testing.assert_frame_equal(
            first.sort_values("group_id").reset_index(drop=True),
            second.sort_values("group_id").reset_index(drop=True),
        )

    def test_all_brands_appear_in_every_partition(self):
        _, assignments = self.build_valid_assignments()

        result = validate_split(
            self.features,
            self.groups,
            assignments,
        )

        for name in ("train", "validation", "test"):
            actual = set(
                self.features.loc[
                    result["split"].eq(name).to_numpy(),
                    "brand",
                ]
            )

            self.assertEqual(actual, {"Audi", "BMW"})

    def test_invalid_group_brand_mapping_is_rejected(self):
        features = self.features.copy()
        features.loc[1, "brand"] = "Different Brand"

        with self.assertRaises(ValueError):
            build_group_summary(
                features,
                self.targets,
                self.groups,
            )

    def test_duplicate_group_assignments_are_rejected(self):
        _, assignments = self.build_valid_assignments()

        duplicate = pd.concat(
            [assignments, assignments.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            validate_split(
                self.features,
                self.groups,
                duplicate,
            )

    def test_missing_group_assignments_are_rejected(self):
        _, assignments = self.build_valid_assignments()

        incomplete = assignments.iloc[:-1].copy()

        with self.assertRaises(ValueError):
            validate_split(
                self.features,
                self.groups,
                incomplete,
            )

    def test_invalid_split_labels_are_rejected(self):
        _, assignments = self.build_valid_assignments()

        invalid = assignments.copy()
        invalid.loc[invalid.index[0], "split"] = "holdout"

        with self.assertRaises(ValueError):
            validate_split(
                self.features,
                self.groups,
                invalid,
            )

    def test_stratum_with_too_few_groups_is_rejected(self):
        summary, _ = self.build_valid_assignments()

        summary.loc[summary.index[0], "stratum"] = (
            "single_group_stratum"
        )

        self.assertEqual(
            summary["stratum"].value_counts()["single_group_stratum"],
            1,
        )

        with self.assertRaises(ValueError):
            assign_group_splits(summary)


if __name__ == "__main__":
    unittest.main()
