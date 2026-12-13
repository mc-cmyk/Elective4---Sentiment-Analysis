import unittest

import pandas as pd

from dashboard.csv_input import prepare_reviews, suggested_columns


class CsvInputTests(unittest.TestCase):
    def test_suggested_columns_recognizes_common_export_headers(self):
        columns = ["Store Name", "created_at", "overall", "comment"]

        self.assertEqual(
            suggested_columns(columns),
            {
                "branch": "Store Name",
                "review_date": "created_at",
                "rating": "overall",
                "review_text": "comment",
            },
        )

    def test_prepare_reviews_maps_ratings_and_converts_dates(self):
        source = pd.DataFrame({
            "store": ["Central", "East", "West"],
            "date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "stars": [1, 3, 5],
            "feedback": ["cold food", "okay", "great service"],
        })

        reviews, errors = prepare_reviews(source, {
            "branch": "store",
            "review_date": "date",
            "rating": "stars",
            "review_text": "feedback",
        })

        self.assertEqual(errors, [])
        self.assertEqual(reviews["sentiment"].tolist(), ["Negative", "Neutral", "Positive"])
        self.assertEqual(reviews["Branch"].tolist(), ["Central", "East", "West"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(reviews["review_date"]))

    def test_prepare_reviews_reports_invalid_rows_without_skipping_them(self):
        source = pd.DataFrame({
            "branch": ["Central", ""],
            "date": ["not a date", "2025-01-02"],
            "rating": [6, 4],
            "text": ["bad", ""],
        })

        reviews, errors = prepare_reviews(source, {
            "branch": "branch",
            "review_date": "date",
            "rating": "rating",
            "review_text": "text",
        })

        self.assertIsNone(reviews)
        self.assertEqual(len(errors), 5)
        self.assertTrue(any("invalid review date" in error for error in errors))
        self.assertTrue(any("rating outside 1–5" in error for error in errors))

    def test_prepare_reviews_requires_distinct_columns(self):
        source = pd.DataFrame({"value": ["Central"]})

        reviews, errors = prepare_reviews(source, {
            "branch": "value",
            "review_date": "value",
            "rating": "value",
            "review_text": "value",
        })

        self.assertIsNone(reviews)
        self.assertIn("Each required field must use a different CSV column.", errors)


if __name__ == "__main__":
    unittest.main()
