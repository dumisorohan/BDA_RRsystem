from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent
REVIEWS_PATH = BASE_DIR / "data" / "processed" / "reviews"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_interactions"
TEST_PATH = BASE_DIR / "data" / "processed" / "test_interactions"


def split_interactions(reviews: DataFrame):
    required = {"user_id", "business_id", "stars", "date"}
    missing = sorted(required - set(reviews.columns))
    if missing:
        raise ValueError(
            "Review data is missing required columns: " + ", ".join(missing)
        )

    interactions = (
        reviews
        .select(
            "user_id",
            "business_id",
            F.col("stars").cast("double").alias("rating"),
            F.to_timestamp("date").alias("date")
        )
        .filter(
            F.col("user_id").isNotNull()
            & F.col("business_id").isNotNull()
            & F.col("rating").between(1, 5)
            & F.col("date").isNotNull()
        )
        .groupBy("user_id", "business_id")
        .agg(
            F.avg("rating").alias("rating"),
            F.max("date").alias("date")
        )
    )

    user_window = Window.partitionBy("user_id")
    latest_window = user_window.orderBy(
        F.col("date").desc_nulls_last(),
        F.col("business_id").asc()
    )
    ranked = (
        interactions
        .withColumn("interaction_count", F.count("*").over(user_window))
        .withColumn("latest_rank", F.row_number().over(latest_window))
    )

    test_condition = (
        (F.col("interaction_count") >= 2)
        & (F.col("latest_rank") == 1)
    )
    train = ranked.filter(~test_condition).select(
        "user_id", "business_id", "rating", "date"
    )
    test = ranked.filter(test_condition).select(
        "user_id", "business_id", "rating", "date"
    )
    return train, test


def main():
    spark = (
        SparkSession.builder
        .appName("YelpInteractionSplit")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    try:
        if not REVIEWS_PATH.exists():
            raise FileNotFoundError(
                f"Cleaned reviews not found at {REVIEWS_PATH}. "
                "Run src/02_data_cleaning.py first."
            )

        reviews = spark.read.parquet(str(REVIEWS_PATH))
        train, test = split_interactions(reviews)
        train_count = train.count()
        test_count = test.count()

        train.write.mode("overwrite").parquet(str(TRAIN_PATH))
        test.write.mode("overwrite").parquet(str(TEST_PATH))

        print(f"Training interactions: {train_count:,}")
        print(f"Held-out latest interactions: {test_count:,}")
        print("Split strategy: latest interaction per user with >=2 items")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()