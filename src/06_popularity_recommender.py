
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent

RESTAURANTS_PATH = BASE_DIR / "data" / "processed" / "restaurants"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_interactions"

OUTPUT_PATH = (
    BASE_DIR / "data" / "recommendations" / "popularity"
)


def create_spark():

    return (
        SparkSession.builder
        .appName("PopularityRecommender")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def main():

    spark = create_spark()

    try:

        restaurants = spark.read.parquet(
            str(RESTAURANTS_PATH)
        )

        if not TRAIN_PATH.exists():
            raise FileNotFoundError(
                f"Training interactions not found at {TRAIN_PATH}. "
                "Run the preparation and interaction-split stages first."
            )
        reviews = spark.read.parquet(str(TRAIN_PATH))

        # Calculate actual review counts from cleaned interactions

        review_stats = reviews.groupBy(
            "business_id"
        ).agg(
            F.count("*").alias("actual_review_count"),
            F.avg("rating").alias("actual_average_rating")
        )

        df = restaurants.join(
            review_stats,
            on="business_id",
            how="inner"
        )

        global_average = df.agg(
            F.avg("actual_average_rating")
        ).first()[0]

        minimum_reviews = df.approxQuantile(
            "actual_review_count",
            [0.60],
            0.01
        )[0]

        print("Global average:", global_average)
        print("Minimum review threshold:", minimum_reviews)

        recommendations = df.withColumn(
            "popularity_score",
            (
                (
                    F.col("actual_review_count")
                    /
                    (
                        F.col("actual_review_count")
                        + F.lit(minimum_reviews)
                    )
                )
                * F.col("actual_average_rating")
            )
            +
            (
                (
                    F.lit(minimum_reviews)
                    /
                    (
                        F.col("actual_review_count")
                        + F.lit(minimum_reviews)
                    )
                )
                * F.lit(global_average)
            )
        )

        recommendations = recommendations.select(
            "business_id",
            "name",
            "city",
            "categories",
            "actual_average_rating",
            "actual_review_count",
            "popularity_score"
        )

        recommendations = recommendations.orderBy(
            F.desc("popularity_score")
        )

        print("\nTOP 20 POPULAR RESTAURANTS")

        recommendations.show(20, truncate=False)

        recommendations.write.mode(
            "overwrite"
        ).parquet(str(OUTPUT_PATH))

        print("\nPOPULARITY RECOMMENDER COMPLETED!")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
