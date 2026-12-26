import importlib.util
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructField, StructType


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_ROOT / "src" / "05_eda_reviews.py"
SPEC = importlib.util.spec_from_file_location("eda_reviews", MODULE_PATH)
eda_reviews = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = eda_reviews
SPEC.loader.exec_module(eda_reviews)

USER_EDA_PATH = PROJECT_ROOT / "src" / "04_eda_users.py"
USER_EDA_SPEC = importlib.util.spec_from_file_location("user_eda", USER_EDA_PATH)
user_eda = importlib.util.module_from_spec(USER_EDA_SPEC)
sys.modules[USER_EDA_SPEC.name] = user_eda
USER_EDA_SPEC.loader.exec_module(user_eda)


class ReviewsEdaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("ReviewsEdaTest")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .getOrCreate()
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def setUp(self):
        schema = StructType([
            StructField("stars", StringType(), True),
            StructField("date", StringType(), True),
            StructField("text", StringType(), True),
        ])
        rows = [
            ("5", "2024-01-15 12:00:00", " Great meal "),
            ("1", "2024-01-16 00:00:00", None),
            ("3", "2024-02-01 09:00:00", "Okay"),
        ]
        self.reviews = self.spark.createDataFrame(rows, schema)

    def test_prepare_reviews_casts_and_derives_eda_fields(self):
        prepared = eda_reviews.prepare_reviews(self.reviews)

        self.assertEqual(prepared.count(), 3)
        rows = prepared.orderBy("date").select(
            "stars", "text_length", "review_year", "review_month"
        ).collect()
        self.assertEqual(
            [tuple(row) for row in rows],
            [
                (5.0, 10, 2024, "2024-01"),
                (1.0, 0, 2024, "2024-01"),
                (3.0, 4, 2024, "2024-02"),
            ],
        )

    def test_review_aggregations_return_counts_and_text_quality(self):
        prepared = eda_reviews.prepare_reviews(self.reviews)
        general = eda_reviews.calculate_general_statistics(prepared).first()
        text_stats = eda_reviews.calculate_text_statistics(prepared).first()

        self.assertEqual(general.total_reviews, 3)
        self.assertEqual(general.average_rating, 3.0)
        self.assertEqual(general.reviews_with_missing_text, 1)
        self.assertEqual(text_stats.empty_or_missing_text, 1)
        self.assertEqual(text_stats.minimum_text_length, 0)
        self.assertEqual(text_stats.maximum_text_length, 10)

    def test_date_and_rating_distributions_are_aggregated(self):
        prepared = eda_reviews.prepare_reviews(self.reviews)

        year_rows = eda_reviews.reviews_per_year(prepared).collect()
        month_rows = eda_reviews.reviews_per_month(prepared).collect()
        rating_rows = eda_reviews.rating_distribution(prepared).collect()

        self.assertEqual(
            [(row.review_year, row["count"]) for row in year_rows],
            [(2024, 3)],
        )
        self.assertEqual(
            [(row.review_month, row["count"]) for row in month_rows],
            [("2024-01", 2), ("2024-02", 1)],
        )
        self.assertEqual(
            [(row.stars, row["count"]) for row in rating_rows],
            [(1.0, 1), (3.0, 1), (5.0, 1)],
        )

    def test_missing_required_column_fails_with_a_clear_error(self):
        incomplete = self.spark.createDataFrame([(1.0,)], ["stars"])

        with self.assertRaisesRegex(ValueError, "date.*text"):
            eda_reviews.prepare_reviews(incomplete)

    def test_user_eda_sample_is_bounded_and_falls_back_when_empty(self):
        dataframe = self.spark.createDataFrame(
            [(1,), (2,), (3,)],
            ["restaurant_review_count"]
        )

        with patch.object(user_eda, "MAX_PLOT_ROWS", 2):
            sample = user_eda._sample_to_pandas(dataframe, fraction=0.0)

        self.assertEqual(sample["restaurant_review_count"].tolist(), [1, 2])

    def test_review_length_chart_saves_a_bounded_sample(self):
        prepared = eda_reviews.prepare_reviews(self.reviews)

        with TemporaryDirectory(dir=PROJECT_ROOT / "data") as temp_dir:
            results_dir = Path(temp_dir) / "results"
            figures_dir = Path(temp_dir) / "figures"
            results_dir.mkdir()
            figures_dir.mkdir()

            with (
                patch.object(eda_reviews, "RESULTS_DIR", results_dir),
                patch.object(eda_reviews, "FIGURES_DIR", figures_dir),
            ):
                eda_reviews._plot_review_length_distribution(prepared)

            sample_path = results_dir / "review_length_sample.csv"
            figure_path = figures_dir / "14_review_text_length.png"
            self.assertTrue(sample_path.exists())
            self.assertTrue(figure_path.exists())
            self.assertLessEqual(len(pd.read_csv(sample_path)), 3)


if __name__ == "__main__":
    unittest.main()