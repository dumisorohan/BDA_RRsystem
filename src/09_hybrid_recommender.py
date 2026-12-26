
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


BASE_DIR = Path(__file__).resolve().parent.parent

ALS_PATH = (
    BASE_DIR / "data" / "recommendations"
    / "collaborative" / "top_recommendations"
)

CONTENT_PATH = (
    BASE_DIR / "data" / "recommendations"
    / "content_based"
)

POPULARITY_PATH = (
    BASE_DIR / "data" / "recommendations"
    / "popularity"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "recommendations" / "hybrid"
)


def create_spark():

    return (
        SparkSession.builder
        .appName("HybridRecommendationSystem")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def normalize(df, score_column, output_column):

    window = Window.partitionBy("user_id")

    df = df.withColumn(
        "min_score",
        F.min(score_column).over(window)
    )

    df = df.withColumn(
        "max_score",
        F.max(score_column).over(window)
    )

    df = df.withColumn(
        output_column,
        F.when(
            F.col("max_score") == F.col("min_score"),
            0.5
        ).otherwise(
            (
                F.col(score_column) - F.col("min_score")
            ) / (
                F.col("max_score") - F.col("min_score")
            )
        )
    )

    return df.drop("min_score", "max_score")


def main():

    spark = create_spark()

    try:

        als = spark.read.parquet(str(ALS_PATH))

        content = spark.read.parquet(str(CONTENT_PATH))

        popularity = spark.read.parquet(
            str(POPULARITY_PATH)
        )

        # Prepare ALS scores

        als = als.select("user_id", "business_id", "als_score")

        # Prepare content scores

        content = content.select(
            "user_id",
            "business_id",
            "content_score"
        )

        # Normalize individual recommendation scores

        als = normalize(
            als,
            "als_score",
            "als_normalized"
        )

        content = normalize(
            content,
            "content_score",
            "content_normalized"
        )

        # Combine ALS and Content-Based candidates

        combined = als.join(
            content,
            on=["user_id", "business_id"],
            how="full_outer"
        )

        combined = combined.fillna({
            "als_normalized": 0.0,
            "content_normalized": 0.0
        })

        # Add popularity

        popularity = popularity.select(
            "business_id",
            "name",
            "city",
            "categories",
            "popularity_score"
        )

        combined = combined.join(
            popularity,
            on="business_id",
            how="left"
        )

        # Normalize global popularity score

        global_stats = popularity.agg(
            F.min("popularity_score").alias("min_pop"),
            F.max("popularity_score").alias("max_pop")
        ).first()

        min_pop = global_stats["min_pop"]
        max_pop = global_stats["max_pop"]

        if min_pop is None or max_pop is None:
            raise ValueError("Popularity dataset is empty.")

        if max_pop == min_pop:
            combined = combined.withColumn(
                "popularity_normalized",
                F.lit(0.5)
            )
        else:
            combined = combined.withColumn(
                "popularity_normalized",
                (
                    F.col("popularity_score") - F.lit(min_pop)
                ) / F.lit(max_pop - min_pop)
            )

        combined = combined.fillna({
            "popularity_normalized": 0.0
        })

        # Hybrid score

        combined = combined.withColumn(
            "hybrid_score",
            0.50 * F.col("als_normalized")
            + 0.30 * F.col("content_normalized")
            + 0.20 * F.col("popularity_normalized")
        )

        # Remove restaurants without valid identifiers

        combined = combined.filter(
            F.col("user_id").isNotNull()
            & F.col("business_id").isNotNull()
        )

        # Top 10 per user

        window = Window.partitionBy(
            "user_id"
        ).orderBy(
            F.desc("hybrid_score"), F.asc("business_id")
        )

        recommendations = (
            combined
            .withColumn(
                "rank",
                F.row_number().over(window)
            )
            .filter(F.col("rank") <= 10)
        )

        recommendations.select(
            "user_id",
            "business_id",
            "name",
            "city",
            "hybrid_score",
            "als_normalized",
            "content_normalized",
            "popularity_normalized",
            "rank"
        ).write.mode(
            "overwrite"
        ).parquet(str(OUTPUT_PATH))

        print("\nHYBRID RECOMMENDATIONS")

        recommendations.show(20, truncate=False)

        print("\nHYBRID RECOMMENDER COMPLETED!")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
