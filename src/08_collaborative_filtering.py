
import argparse
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import Window
from pyspark.sql import functions as F

from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.ml.evaluation import RegressionEvaluator


BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_interactions"
TEST_PATH = BASE_DIR / "data" / "processed" / "test_interactions"
ALS_SEEN_PATH = BASE_DIR / "data" / "processed" / "als_train_by_batch"
RESTAURANTS_PATH = BASE_DIR / "data" / "processed" / "restaurants"

MODEL_PATH = BASE_DIR / "data" / "models" / "als"

OUTPUT_PATH = (
    BASE_DIR / "data" / "recommendations" / "collaborative"
)

RESULTS_PATH = BASE_DIR / "data" / "results"
RECOMMENDATION_BATCH_SIZE = 20000
RECOMMENDATION_CANDIDATE_COUNT = 50


def create_spark():

    return (
        SparkSession.builder
        .appName("ALSRecommendationSystem")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def index_train_test(train, test):
    user_indexer = StringIndexer(
        inputCol="user_id",
        outputCol="user_index",
        handleInvalid="skip"
    )
    user_model = user_indexer.fit(train)
    indexed_train = user_model.transform(train)
    indexed_test = user_model.transform(test)

    business_indexer = StringIndexer(
        inputCol="business_id",
        outputCol="business_index",
        handleInvalid="skip"
    )
    business_model = business_indexer.fit(indexed_train)
    indexed_train = business_model.transform(indexed_train)
    indexed_test = business_model.transform(indexed_test)

    def select_indexed(dataframe):
        return dataframe.select(
            F.col("user_index").cast("int").alias("user_id"),
            F.col("business_index").cast("int").alias("business_id"),
            F.col("rating").cast("float").alias("rating")
        )

    return (
        select_indexed(indexed_train),
        select_indexed(indexed_test),
        user_model,
        business_model
    )


def map_interactions(interactions, user_mapping, business_mapping):
    indexed = interactions.alias("source").join(
        user_mapping.select("user_id", "original_user_id").alias("users"),
        F.col("source.user_id") == F.col("users.original_user_id"),
        "inner"
    ).join(
        business_mapping.select(
            "business_id", "original_business_id"
        ).alias("businesses"),
        F.col("source.business_id") == F.col(
            "businesses.original_business_id"
        ),
        "inner"
    )
    return indexed.select(
        F.col("users.user_id").cast("int").alias("user_id"),
        F.col("businesses.business_id").cast("int").alias("business_id"),
        F.col("source.rating").cast("float").alias("rating")
    )


def build_recommendations_for_user_batch(
    model,
    batch_user_mapping,
    batch_seen,
    business_mapping,
    restaurants,
    candidate_count=RECOMMENDATION_CANDIDATE_COUNT,
    recommendation_count=10
):
    recommendations = (
        model.recommendForUserSubset(
            batch_user_mapping.select(
                F.col("user_id").cast("int").alias("user_id")
            ),
            candidate_count
        )
        .select("user_id", F.explode("recommendations").alias("rec"))
        .select(
            "user_id",
            F.col("rec.business_id").cast("int").alias("business_id"),
            F.col("rec.rating").alias("predicted_rating")
        )
    )
    recommendations = recommendations.alias("recommendation").join(
        batch_seen.alias("seen"),
        (F.col("recommendation.user_id") == F.col("seen.user_id"))
        & (
            F.col("recommendation.business_id")
            == F.col("seen.business_id")
        ),
        "left_anti"
    ).select("recommendation.*")
    recommendation_window = Window.partitionBy("user_id").orderBy(
        F.desc("predicted_rating"), F.asc("business_id")
    )
    recommendations = (
        recommendations
        .withColumn("rank", F.row_number().over(recommendation_window))
        .filter(F.col("rank") <= recommendation_count)
        .join(batch_user_mapping, on="user_id", how="inner")
        .join(business_mapping, on="business_id", how="inner")
    )
    restaurant_info = restaurants.select(
        F.col("business_id").alias("original_business_id"),
        "name", "city", "categories"
    )
    return recommendations.join(
        restaurant_info, on="original_business_id", how="left"
    ).select(
        F.col("original_user_id").alias("user_id"),
        "original_business_id",
        F.col("original_business_id").alias("business_id"),
        "name", "city", "categories",
        F.col("predicted_rating").alias("als_score"),
        "rank"
    )


def main(reuse_model=False):
    spark = create_spark()
    try:
        for path, label in [
            (TRAIN_PATH, "training interactions"),
            (TEST_PATH, "held-out interactions"),
            (RESTAURANTS_PATH, "cleaned restaurants")
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{label.capitalize()} not found at {path}. "
                    "Run the preparation and interaction-split stages first."
                )

        train_raw = spark.read.parquet(str(TRAIN_PATH)).select(
            "user_id", "business_id", "rating"
        )
        test_raw = spark.read.parquet(str(TEST_PATH)).select(
            "user_id", "business_id", "rating"
        )
        restaurants = spark.read.parquet(str(RESTAURANTS_PATH))
        user_mapping_path = OUTPUT_PATH / "user_mapping"
        business_mapping_path = OUTPUT_PATH / "business_mapping"

        if reuse_model:
            required_artifacts = [MODEL_PATH, user_mapping_path, business_mapping_path]
            missing = [path for path in required_artifacts if not path.exists()]
            if missing:
                raise FileNotFoundError(
                    "Cannot reuse ALS; model or ID mappings are missing: "
                    + ", ".join(str(path) for path in missing)
                )
            model = ALSModel.load(str(MODEL_PATH))
            user_mapping_df = spark.read.parquet(str(user_mapping_path))
            business_mapping_df = spark.read.parquet(str(business_mapping_path))
            train = map_interactions(
                train_raw, user_mapping_df, business_mapping_df
            )
            test = map_interactions(
                test_raw, user_mapping_df, business_mapping_df
            )
            print("Loaded saved ALS model and ID mappings.")
        else:
            train, test, user_model, business_model = index_train_test(
                train_raw,
                test_raw
            )
            user_mapping_df = spark.createDataFrame(
                [
                    (index, value)
                    for index, value in enumerate(user_model.labels)
                ],
                ["user_id", "original_user_id"]
            )
            business_mapping_df = spark.createDataFrame(
                [
                    (index, value)
                    for index, value in enumerate(business_model.labels)
                ],
                ["business_id", "original_business_id"]
            )
            als = ALS(
                userCol="user_id",
                itemCol="business_id",
                ratingCol="rating",
                rank=10,
                maxIter=10,
                regParam=0.1,
                coldStartStrategy="drop",
                nonnegative=True,
                implicitPrefs=False,
                seed=42
            )
            print("\nTraining ALS model...")
            model = als.fit(train)
            model.write().overwrite().save(str(MODEL_PATH))
            user_mapping_df.write.mode("overwrite").parquet(
                str(user_mapping_path)
            )
            business_mapping_df.write.mode("overwrite").parquet(
                str(business_mapping_path)
            )

        predictions = model.transform(test)
        predictions = predictions.dropna(subset=["prediction"])

        rmse_evaluator = RegressionEvaluator(
            metricName="rmse",
            labelCol="rating",
            predictionCol="prediction"
        )
        rmse = rmse_evaluator.evaluate(predictions)
        mae_evaluator = RegressionEvaluator(
            metricName="mae",
            labelCol="rating",
            predictionCol="prediction"
        )
        mae = mae_evaluator.evaluate(predictions)
        print("\nALS EVALUATION")
        print("RMSE:", rmse)
        print("MAE:", mae)
        original_predictions = (
            predictions
            .join(user_mapping_df, on="user_id", how="inner")
            .join(business_mapping_df, on="business_id", how="inner")
            .select(
                F.col("original_user_id").alias("user_id"),
                F.col("original_business_id").alias("business_id"),
                "rating", "prediction"
            )
        )
        original_predictions.write.mode("overwrite").parquet(
            str(RESULTS_PATH / "als_predictions")
        )

        seen_by_batch = train.select("user_id", "business_id").withColumn(
            "user_batch",
            F.floor(
                F.col("user_id") / F.lit(RECOMMENDATION_BATCH_SIZE)
            ).cast("int")
        )
        seen_by_batch.write.mode("overwrite").partitionBy("user_batch").parquet(
            str(ALS_SEEN_PATH)
        )
        user_count = user_mapping_df.count()
        if user_count == 0:
            raise ValueError("ALS training produced no indexed users.")

        recommendations_path = OUTPUT_PATH / "top_recommendations"
        for batch_number, start in enumerate(
            range(0, user_count, RECOMMENDATION_BATCH_SIZE)
        ):
            end = min(start + RECOMMENDATION_BATCH_SIZE, user_count)
            batch_user_mapping = user_mapping_df.filter(
                (F.col("user_id") >= start) & (F.col("user_id") < end)
            )
            batch_seen = (
                spark.read.parquet(str(ALS_SEEN_PATH))
                .filter(F.col("user_batch") == batch_number)
                .select("user_id", "business_id")
            )
            batch_recommendations = build_recommendations_for_user_batch(
                model,
                batch_user_mapping,
                batch_seen,
                business_mapping_df,
                restaurants
            )
            write_mode = "overwrite" if batch_number == 0 else "append"
            batch_recommendations.write.mode(write_mode).parquet(
                str(recommendations_path)
            )
            print(
                f"Wrote ALS recommendations for users {start:,}–{end - 1:,}."
            )

        print("\nTOP ALS RECOMMENDATIONS")
        spark.read.parquet(str(recommendations_path)).show(20, truncate=False)
        print("\nALS COLLABORATIVE FILTERING COMPLETED!")
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-model",
        action="store_true",
        help="Reuse an existing ALS model and matching ID mappings."
    )
    main(reuse_model=parser.parse_args().reuse_model)
