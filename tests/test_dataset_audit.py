
import csv
import tempfile
import unittest
from pathlib import Path

from scripts.audit_datasets import audit_file, read_csv


class DatasetAuditTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_csv(self, filename, headers, rows):
        file_path = self.folder / filename

        with file_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(rows)

        return file_path

    def test_counts_records_and_columns(self):
        file_path = self.create_csv(
            "cars.csv",
            ["model", "price"],
            [
                ["3 Series", "20000"],
                ["5 Series", "30000"],
            ],
        )

        result = audit_file(file_path)

        self.assertEqual(result["records"], 2)
        self.assertEqual(result["columns"], 2)

    def test_detects_duplicate_rows_ignoring_whitespace(self):
        file_path = self.create_csv(
            "cars.csv",
            ["model", "price"],
            [
                ["BMW", "20000"],
                [" BMW ", " 20000 "],
                ["Audi", "18000"],
            ],
        )

        result = audit_file(file_path)

        self.assertEqual(result["duplicates"], 1)

    def test_detects_missing_values(self):
        file_path = self.create_csv(
            "cars.csv",
            ["model", "price"],
            [
                ["BMW", "20000"],
                ["Audi", ""],
                ["", "15000"],
            ],
        )

        result = audit_file(file_path)

        self.assertEqual(result["missing"]["price"], 1)
        self.assertEqual(result["missing"]["model"], 1)

    def test_detects_malformed_row_lengths(self):
        file_path = self.create_csv(
            "cars.csv",
            ["model", "price"],
            [
                ["BMW", "20000"],
                ["Audi"],
                ["Mercedes", "25000", "unexpected"],
            ],
        )

        result = audit_file(file_path)

        self.assertEqual(result["malformed_rows"], 2)

    def test_price_summary_rejects_malformed_values(self):
        file_path = self.create_csv(
            "cars.csv",
            ["model", "price"],
            [
                ["BMW", "£20,000"],
                ["Audi", "18000"],
                ["Mercedes", "£1,2x3"],
                ["Ford", "not available"],
            ],
        )

        result = audit_file(file_path)
        summary = result["price_summary"]["price"]

        self.assertEqual(summary["valid"], 2)
        self.assertEqual(summary["invalid"], 2)
        self.assertEqual(summary["minimum"], 18000.0)
        self.assertEqual(summary["maximum"], 20000.0)

    def test_empty_file_is_reported(self):
        file_path = self.folder / "empty.csv"
        file_path.write_text("", encoding="utf-8")

        result = audit_file(file_path)

        self.assertEqual(result["error"], "Empty file")

    def test_header_only_file_has_zero_records(self):
        file_path = self.create_csv(
            "cars.csv",
            ["model", "price"],
            [],
        )

        result = audit_file(file_path)

        self.assertEqual(result["records"], 0)
        self.assertEqual(result["duplicates"], 0)

    def test_cp1252_file_can_be_read(self):
        file_path = self.folder / "cars.csv"
        file_path.write_bytes(
            "model,price\nCafé,20000\n".encode("cp1252")
        )

        rows = read_csv(file_path)

        self.assertEqual(rows[1][0], "Café")


if __name__ == "__main__":
    unittest.main()
