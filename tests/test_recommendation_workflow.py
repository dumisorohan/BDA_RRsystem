import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile


BASE_DIR = Path(__file__).resolve().parent.parent
if not Path(os.environ.get("PYSPARK_PYTHON", "")).is_file():
    os.environ["PYSPARK_PYTHON"] = sys.executable


def load_script(module_name, file_name):
    module_path = BASE_DIR / "src" / file_name
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split_module = load_script("interaction_split", "02b_interaction_split.py")
quality_module = load_script("data_quality", "06_data_quality.py")
content_module = load_script(
    "content_recommender", "07_content_based_recommender.py"
)
als_module = load_script("collaborative_recommender", "08_collaborative_filtering.py")
cluster_module = load_script("restaurant_clustering", "04_restaurant_clustering.py")
evaluation_module = load_script("model_evaluation", "10_model_evaluation.py")
report_module = load_script("report_generator", "11_generate_reports.py")

from pyspark.ml.linalg import Vectors
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType
)


class RecommendationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("RecommendationWorkflowTests")
            .master("local[2]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_interaction_split_holds_out_latest_pair_per_eligible_user(self):
        schema = StructType([
            StructField("user_id", StringType(), False),
            StructField("business_id", StringType(), False),
            StructField("stars", DoubleType(), False),
            StructField("date", StringType(), False)
        ])
        rows = [
            ("u1", "b1", 5.0, "2024-01-01"),
            ("u1", "b1", 3.0, "2024-01-02"),
            ("u1", "b2", 4.0, "2024-02-01"),
            ("u2", "b1", 5.0, "2024-01-05"),
            ("u3", "b3", 2.0, "2024-01-01"),
            ("u3", "b4", 5.0, "2024-03-01")
        ]
        reviews = self.spark.createDataFrame(rows, schema)

        train, test = split_module.split_interactions(reviews)

        self.assertEqual(
            {(row.user_id, row.business_id) for row in test.collect()},
            {("u1", "b2"), ("u3", "b4")}
        )
        train_rows = {
            (row.user_id, row.business_id): row.rating
            for row in train.collect()
        }
        self.assertEqual(train_rows[("u1", "b1")], 4.0)
        self.assertIn(("u2", "b1"), train_rows)

    def test_quality_profile_counts_duplicate_keys_and_invalid_values(self):
        schema = StructType([
            StructField("review_id", StringType(), True),
            StructField("stars", DoubleType(), True)
        ])
        dataframe = self.spark.createDataFrame(
            [("r1", 5.0), ("r1", 6.0), (None, None)],
            schema
        )

        profile = quality_module.profile_dataset(
            "reviews", dataframe, "review_id"
        )

        self.assertEqual(profile["row_count"], 3)
        self.assertEqual(profile["duplicate_id_count"], 1)
        self.assertEqual(profile["null_id_row_count"], 1)
        self.assertEqual(profile["invalid_rating_count"], 2)

    def test_als_id_mappings_are_fitted_on_train_and_skip_cold_items(self):
        train = self.spark.createDataFrame([
            ("u1", "b1", 5.0),
            ("u1", "b2", 4.0),
            ("u2", "b1", 3.0)
        ], ["user_id", "business_id", "rating"])
        test = self.spark.createDataFrame([
            ("u1", "b2", 5.0),
            ("u1", "b3", 4.0),
            ("u3", "b1", 2.0)
        ], ["user_id", "business_id", "rating"])

        indexed_train, indexed_test, user_model, business_model = (
            als_module.index_train_test(train, test)
        )

        self.assertEqual(indexed_train.count(), 3)
        self.assertEqual(indexed_test.count(), 1)
        self.assertEqual(set(user_model.labels), {"u1", "u2"})
        self.assertEqual(set(business_model.labels), {"b1", "b2"})

    def test_als_batch_recommendations_remove_train_interactions(self):
        train_raw = self.spark.createDataFrame([
            ("u1", "b1", 5.0),
            ("u1", "b2", 3.0),
            ("u2", "b1", 4.0),
            ("u2", "b3", 2.0),
            ("u3", "b2", 5.0),
            ("u3", "b3", 4.0)
        ], ["user_id", "business_id", "rating"])
        train, _, user_model, business_model = als_module.index_train_test(
            train_raw, train_raw.limit(0)
        )
        user_mapping = self.spark.createDataFrame(
            [(index, value) for index, value in enumerate(user_model.labels)],
            ["user_id", "original_user_id"]
        )
        business_mapping = self.spark.createDataFrame(
            [
                (index, value)
                for index, value in enumerate(business_model.labels)
            ],
            ["business_id", "original_business_id"]
        )
        model = ALS(
            userCol="user_id",
            itemCol="business_id",
            ratingCol="rating",
            rank=2,
            maxIter=2,
            regParam=0.1,
            seed=42
        ).fit(train)
        batch_mapping = user_mapping.filter("user_id < 2")
        batch_seen = train.join(
            batch_mapping.select("user_id"), on="user_id", how="inner"
        ).select("user_id", "business_id")
        restaurants = self.spark.createDataFrame([
            ("b1", "One", "City", "Thai"),
            ("b2", "Two", "City", "Italian"),
            ("b3", "Three", "City", "Pizza")
        ], ["business_id", "name", "city", "categories"])

        recommendations = als_module.build_recommendations_for_user_batch(
            model, batch_mapping, batch_seen, business_mapping,
            restaurants, candidate_count=3, recommendation_count=2
        )
        results = recommendations.select("user_id", "business_id").collect()
        seen_pairs = {
            (row.user_id, row.business_id) for row in train_raw.collect()
        }

        self.assertTrue(results)
        self.assertTrue(
            all((row.user_id, row.business_id) not in seen_pairs for row in results)
        )

    def test_cluster_count_is_selected_from_measured_candidates(self):
        sample = self.spark.createDataFrame([
            (Vectors.dense(0.0, 0.0),),
            (Vectors.dense(0.1, 0.0),),
            (Vectors.dense(0.0, 0.1),),
            (Vectors.dense(0.1, 0.1),),
            (Vectors.dense(10.0, 10.0),),
            (Vectors.dense(10.1, 10.0),),
            (Vectors.dense(10.0, 10.1),),
            (Vectors.dense(10.1, 10.1),)
        ], ["features"])

        best_k, results = cluster_module.choose_cluster_count(
            sample, candidate_ks=(2, 3)
        )

        self.assertEqual(best_k, max(results, key=lambda row: row["silhouette"])["k"])
        self.assertEqual({row["k"] for row in results}, {2, 3})

    def test_content_recommender_excludes_every_seen_restaurant(self):
        restaurant_schema = StructType([
            StructField("business_id", StringType(), False),
            StructField("name", StringType(), False),
            StructField("categories", StringType(), True),
            StructField("stars", DoubleType(), False),
            StructField("review_count", IntegerType(), False)
        ])
        restaurants = self.spark.createDataFrame([
            ("b1", "Liked", "Restaurants, Thai", 4.0, 10),
            ("b2", "Seen low-rated", "Thai", 5.0, 500),
            ("b3", "Candidate", "Thai", 4.8, 100),
            ("b4", "Other cuisine", "Italian", 4.5, 100)
        ], restaurant_schema)
        interaction_schema = StructType([
            StructField("user_id", StringType(), False),
            StructField("business_id", StringType(), False),
            StructField("rating", DoubleType(), False)
        ])
        interactions = self.spark.createDataFrame([
            ("u1", "b1", 5.0),
            ("u1", "b2", 2.0)
        ], interaction_schema)

        recommendations = content_module.build_content_recommendations(
            restaurants, interactions, candidates_per_category=10
        )
        results = recommendations.collect()

        self.assertEqual([row.business_id for row in results], ["b3"])

    def test_content_scores_use_training_ratings_not_catalog_aggregates(self):
        restaurant_schema = StructType([
            StructField("business_id", StringType(), False),
            StructField("name", StringType(), False),
            StructField("categories", StringType(), True),
            StructField("stars", DoubleType(), False),
            StructField("review_count", IntegerType(), False)
        ])
        restaurants = self.spark.createDataFrame([
            ("liked", "Liked", "Restaurants, Thai", 5.0, 1000),
            ("train_favorite", "Train favorite", "Thai", 1.0, 1),
            ("train_low", "Train low", "Thai", 5.0, 1000)
        ], restaurant_schema)
        interactions = self.spark.createDataFrame([
            ("u1", "liked", 5.0),
            ("u2", "train_favorite", 5.0),
            ("u3", "train_favorite", 5.0),
            ("u4", "train_low", 1.0),
            ("u5", "train_low", 1.0)
        ], ["user_id", "business_id", "rating"])

        original = content_module.build_content_recommendations(
            restaurants, interactions, candidates_per_category=10
        ).orderBy("rank").collect()
        changed_aggregates = restaurants.withColumn(
            "stars",
            F.when(F.col("business_id") == "train_favorite", 5.0)
            .otherwise(1.0)
        ).withColumn(
            "review_count",
            F.when(F.col("business_id") == "train_favorite", 1000)
            .otherwise(1)
        )
        changed = content_module.build_content_recommendations(
            changed_aggregates, interactions, candidates_per_category=10
        ).orderBy("rank").collect()

        self.assertEqual(original[0].business_id, "train_favorite")
        self.assertEqual(
            [(row.business_id, row.content_score) for row in original],
            [(row.business_id, row.content_score) for row in changed]
        )

    def test_ranking_metrics_use_actual_recommendation_positions(self):
        heldout = self.spark.createDataFrame([
            ("u1", "b1", 5.0),
            ("u2", "b3", 4.0)
        ], ["user_id", "business_id", "rating"])
        recommendations = self.spark.createDataFrame([
            ("u1", "b4", 1),
            ("u1", "b1", 2),
            ("u2", "b5", 1),
            ("u2", "b6", 2)
        ], ["user_id", "business_id", "rank"])

        metrics = evaluation_module.evaluate_recommendation_list(
            recommendations, heldout, k=2
        )

        self.assertAlmostEqual(metrics["precision_at_k"], 0.25)
        self.assertAlmostEqual(metrics["recall_at_k"], 0.5)
        self.assertAlmostEqual(
            metrics["ndcg_at_k"], 1 / (2 * 1.584962500721156)
        )

    def test_global_popularity_metrics_filter_seen_items_and_rerank(self):
        heldout = self.spark.createDataFrame([
            ("u1", "b2", 5.0),
            ("u2", "b3", 4.0)
        ], ["user_id", "business_id", "rating"])
        training_interactions = self.spark.createDataFrame([
            ("u1", "b1"),
            ("u2", "b1"),
            ("u2", "b2")
        ], ["user_id", "business_id"])
        recommendations = self.spark.createDataFrame([
            ("b1", 4.0),
            ("b2", 3.0),
            ("b3", 2.0),
            ("b4", 1.0)
        ], ["business_id", "popularity_score"])

        metrics = evaluation_module.evaluate_global_recommendations(
            recommendations,
            heldout,
            training_interactions,
            k=2,
            candidate_pool=4
        )

        self.assertAlmostEqual(metrics["precision_at_k"], 0.5)
        self.assertAlmostEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["ndcg_at_k"], 1.0)

    def test_report_generator_creates_valid_docx_and_pptx(self):
        quality = [{
            "dataset": "restaurants",
            "row_count": "5",
            "duplicate_id_count": "0",
            "null_id_row_count": "0",
            "invalid_rating_count": "0"
        }]
        cluster_selection = [
            {"k": "2", "silhouette": "0.31"},
            {"k": "3", "silhouette": "0.42"}
        ]
        cluster_summary = [{
            "cluster": "0",
            "restaurants": "3",
            "average_rating": "4.1",
            "average_reviews": "12.0"
        }]
        sentiment = [{
            "accuracy": "0.8",
            "weighted_f1": "0.79",
            "train_rows": "80",
            "test_rows": "20"
        }]
        eda = {
            "restaurants": {
                "average_rating": "3.8",
                "average_reviews": "42.5"
            },
            "leading_category": {
                "category": "Thai",
                "count": "3"
            },
            "leading_city": {
                "location": "Phoenix, AZ",
                "count": "2"
            },
            "users": {
                "average_restaurant_reviews": "2.5",
                "median_reviews": "1"
            },
            "reviews": {"average_rating": "4.0"},
            "review_text": {
                "average_text_length": "120.0",
                "empty_or_missing_text": "1"
            }
        }
        evaluation = [{
            "model": model,
            "RMSE": "1.0" if model == "ALS" else "",
            "MAE": "0.8" if model == "ALS" else "",
            "Precision@10": "0.1",
            "Recall@10": "0.5",
            "NDCG@10": str(score),
            "ALS_prediction_coverage": "0.9" if model == "ALS" else ""
        } for model, score in [
            ("Popularity", 0.2),
            ("Content-based", 0.3),
            ("ALS", 0.4),
            ("Hybrid", 0.5)
        ]]

        with tempfile.TemporaryDirectory(dir=BASE_DIR) as temporary_dir:
            docx_path = Path(temporary_dir) / "report.docx"
            pptx_path = Path(temporary_dir) / "presentation.pptx"
            report_module.create_docx_report(
                docx_path, quality, cluster_selection, cluster_summary,
                sentiment, evaluation, eda
            )
            report_module.create_presentation(
                pptx_path, quality, cluster_selection, cluster_summary,
                sentiment, evaluation, eda
            )

            self.assertTrue(zipfile.is_zipfile(docx_path))
            self.assertTrue(zipfile.is_zipfile(pptx_path))
            self.assertIn(
                "Hybrid",
                report_module.build_report_content(
                    quality, cluster_selection, cluster_summary,
                    sentiment, evaluation, eda
                )
            )
            document = report_module.Document(docx_path)
            self.assertTrue(any("Rezultate EDA" in p.text for p in document.paragraphs))
            presentation = report_module.Presentation(pptx_path)
            comparison_slide = presentation.slides[7]
            tables = [shape.table for shape in comparison_slide.shapes if shape.has_table]
            self.assertEqual(len(tables), 1)
            self.assertEqual(len(tables[0].columns), 7)
            self.assertEqual(tables[0].cell(4, 0).text, "Hybrid")
            self.assertEqual(tables[0].cell(4, 5).text, "0.500000")


if __name__ == "__main__":
    unittest.main()