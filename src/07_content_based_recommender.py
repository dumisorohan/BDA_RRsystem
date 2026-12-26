
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import Window
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent

RESTAURANTS_PATH = BASE_DIR / "data" / "processed" / "restaurants"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_interactions"

OUTPUT_PATH = (
    BASE_DIR / "data" / "recommendations" / "content_based"
)


def create_spark():

    return (
        SparkSession.builder
        .appName("ContentBasedRecommender")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def build_content_recommendations(
    restaurants,
    interactions,
    max_categories=3,
    candidates_per_category=100,
    recommendation_count=10
):
    restaurant_categories = (
        restaurants
        .select(
            "business_id",
            "name",
            "categories"
        )
        .withColumn(
            "category_tokens",
            F.expr(
                """
                filter(
                    transform(
                        array_distinct(
                            split(coalesce(categories, ''), ',')
                        ),
                        category -> lower(trim(category))
                    ),
                    category -> category != '' and category != 'restaurants'
                )
                """
            )
        )
        .withColumn("category", F.explode("category_tokens"))
        .drop("category_tokens")
    )

    train_item_stats = interactions.groupBy("business_id").agg(
        F.avg("rating").alias("train_average_rating"),
        F.count("*").cast("double").alias("train_interaction_count")
    )
    global_rating = interactions.agg(F.avg("rating")).first()[0]
    global_rating = float(global_rating) if global_rating is not None else 3.5
    smoothing = 10.0
    category_items = restaurant_categories.join(
        train_item_stats,
        on="business_id",
        how="left"
    ).withColumn(
        "train_interaction_count",
        F.coalesce(F.col("train_interaction_count"), F.lit(0.0))
    ).withColumn(
        "train_average_rating",
        F.coalesce(F.col("train_average_rating"), F.lit(global_rating))
    ).withColumn(
        "item_prior",
        (
            F.col("train_interaction_count")
            / (F.col("train_interaction_count") + F.lit(smoothing))
        ) * F.col("train_average_rating")
        + (
            F.lit(smoothing)
            / (F.col("train_interaction_count") + F.lit(smoothing))
        ) * F.lit(global_rating)
    )
    category_window = Window.partitionBy("category").orderBy(
        F.desc("item_prior"), F.desc("train_interaction_count"),
        F.asc("business_id")
    )
    category_items = (
        category_items
        .withColumn("category_rank", F.row_number().over(category_window))
        .filter(F.col("category_rank") <= candidates_per_category)
        .select(
            "category", "business_id", "name", "item_prior"
        )
    )

    liked = (
        interactions
        .filter(F.col("rating") >= 4)
        .select("user_id", "business_id", "rating")
        .join(
            restaurants.select("business_id", "categories"),
            on="business_id",
            how="inner"
        )
        .withColumn(
            "category_tokens",
            F.expr(
                """
                filter(
                    transform(
                        array_distinct(
                            split(coalesce(categories, ''), ',')
                        ),
                        category -> lower(trim(category))
                    ),
                    category -> category != '' and category != 'restaurants'
                )
                """
            )
        )
        .withColumn("category", F.explode("category_tokens"))
        .groupBy("user_id", "category")
        .agg(F.sum("rating").alias("preference_raw"))
    )
    user_window = Window.partitionBy("user_id")
    preference_window = Window.partitionBy("user_id").orderBy(
        F.desc("preference_raw"), F.asc("category")
    )
    preferred_categories = (
        liked
        .withColumn(
            "preference_weight",
            F.col("preference_raw") / F.sum("preference_raw").over(user_window)
        )
        .withColumn("category_rank", F.row_number().over(preference_window))
        .filter(F.col("category_rank") <= max_categories)
        .select("user_id", "category", "preference_weight")
    )

    candidate_pairs = (
        preferred_categories
        .join(category_items, on="category", how="inner")
        .select(
            "user_id",
            F.col("business_id").alias("candidate_id"),
            "name",
            (F.col("preference_weight") * F.col("item_prior")).alias(
                "category_score"
            )
        )
    )
    seen = interactions.select("user_id", "business_id").distinct()
    candidates = candidate_pairs.alias("candidate").join(
        seen.alias("seen"),
        (F.col("candidate.user_id") == F.col("seen.user_id"))
        & (F.col("candidate.candidate_id") == F.col("seen.business_id")),
        "left_anti"
    ).select("candidate.*")

    recommendations = candidates.groupBy(
        "user_id", "candidate_id", "name"
    ).agg(F.sum("category_score").alias("content_score"))
    recommendation_window = Window.partitionBy("user_id").orderBy(
        F.desc("content_score"), F.asc("candidate_id")
    )
    return (
        recommendations
        .withColumn("rank", F.row_number().over(recommendation_window))
        .filter(F.col("rank") <= recommendation_count)
        .select(
            "user_id",
            F.col("candidate_id").alias("business_id"),
            "name",
            "content_score",
            "rank"
        )
    )


def main():
    spark = create_spark()
    try:
        for path, label in [
            (RESTAURANTS_PATH, "cleaned restaurants"),
            (TRAIN_PATH, "training interactions")
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{label.capitalize()} not found at {path}. "
                    "Run the preparation and interaction-split stages first."
                )

        restaurants = spark.read.parquet(str(RESTAURANTS_PATH))
        interactions = spark.read.parquet(str(TRAIN_PATH))
        recommendations = build_content_recommendations(
            restaurants,
            interactions
        )
        print("\nCONTENT-BASED RECOMMENDATIONS")
        recommendations.show(20, truncate=False)
        recommendations.write.mode("overwrite").parquet(str(OUTPUT_PATH))
        print("\nCONTENT-BASED RECOMMENDER COMPLETED!")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
