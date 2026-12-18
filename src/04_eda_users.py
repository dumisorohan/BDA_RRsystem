
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

USERS_PATH = BASE_DIR / "data" / "processed" / "users"
REVIEWS_PATH = BASE_DIR / "data" / "processed" / "reviews"

RESULTS_DIR = BASE_DIR / "data" / "results"
FIGURES_DIR = BASE_DIR / "data" / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SPARK SESSION
# ============================================================

def create_spark_session():

    return (
        SparkSession.builder
        .appName("YelpUsersEDA")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data(spark):

    print("\nLoading cleaned users and reviews...")

    users = spark.read.parquet(str(USERS_PATH))

    reviews = spark.read.parquet(str(REVIEWS_PATH))

    print("Users loaded:", users.count())
    print("Reviews loaded:", reviews.count())

    return users, reviews


# ============================================================
# 4. CALCULATE USER RESTAURANT ACTIVITY
# ============================================================

def calculate_user_activity(users, reviews):

    print("\nCalculating restaurant review activity per user...")

    # Count the number of restaurant reviews written by each user
    user_activity = (
        reviews.groupBy("user_id")
        .agg(
            F.count("*").alias("restaurant_review_count"),
            F.avg("stars").alias("average_restaurant_rating")
        )
    )

    # Join activity information with user profiles
    user_activity = user_activity.join(
        users.select(
            "user_id",
            "name",
            "review_count",
            "average_stars",
            "fans",
            "yelping_since"
        ),
        on="user_id",
        how="left"
    )

    print("Users with restaurant activity:", user_activity.count())

    return user_activity


# ============================================================
# 5. GENERAL USER STATISTICS
# ============================================================

def analyze_general_statistics(user_activity):

    print("\nGENERAL USER STATISTICS")
    print("=" * 60)

    stats = user_activity.agg(
        F.count("*").alias("total_users"),
        F.avg("restaurant_review_count").alias("average_restaurant_reviews"),
        F.min("restaurant_review_count").alias("minimum_reviews"),
        F.max("restaurant_review_count").alias("maximum_reviews"),
        F.expr(
            "percentile_approx(restaurant_review_count, 0.5)"
        ).alias("median_reviews"),
        F.avg("average_restaurant_rating").alias("average_user_rating"),
        F.avg("average_stars").alias("average_yelp_profile_rating"),
        F.avg("fans").alias("average_fans")
    ).first()

    for column, value in stats.asDict().items():

        print(f"{column}: {value}")

    result = pd.DataFrame([stats.asDict()])

    result.to_csv(
        RESULTS_DIR / "user_general_statistics.csv",
        index=False
    )


# ============================================================
# 6. USER ACTIVITY DISTRIBUTION
# ============================================================

def analyze_user_activity_distribution(user_activity):

    print("\nUSER ACTIVITY DISTRIBUTION")
    print("=" * 60)

    # Define activity groups
    activity_groups = user_activity.withColumn(
        "activity_group",
        F.when(
            F.col("restaurant_review_count") == 1,
            "1 review"
        )
        .when(
            F.col("restaurant_review_count").between(2, 5),
            "2-5 reviews"
        )
        .when(
            F.col("restaurant_review_count").between(6, 10),
            "6-10 reviews"
        )
        .when(
            F.col("restaurant_review_count").between(11, 20),
            "11-20 reviews"
        )
        .otherwise("More than 20 reviews")
    )

    distribution = (
        activity_groups.groupBy("activity_group")
        .count()
    )

    distribution.show()

    pdf = distribution.toPandas()

    order = [
        "1 review",
        "2-5 reviews",
        "6-10 reviews",
        "11-20 reviews",
        "More than 20 reviews"
    ]

    pdf["activity_group"] = pd.Categorical(
        pdf["activity_group"],
        categories=order,
        ordered=True
    )

    pdf = pdf.sort_values("activity_group")

    pdf.to_csv(
        RESULTS_DIR / "user_activity_distribution.csv",
        index=False
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=pdf,
        x="activity_group",
        y="count",
        color="steelblue"
    )

    plt.title("Distribution of Users by Restaurant Review Activity")
    plt.xlabel("Number of Restaurant Reviews")
    plt.ylabel("Number of Users")
    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "07_user_activity_distribution.png",
        dpi=300
    )

    plt.close()

    print("User activity distribution chart saved.")


# ============================================================
# 7. NUMBER OF REVIEWS PER USER
# ============================================================

def analyze_reviews_per_user(user_activity):

    print("\nREVIEWS PER USER")
    print("=" * 60)

    # Obtain a sample to avoid collecting the entire dataset
    pdf = (
        user_activity
        .select("restaurant_review_count")
        .sample(
            withReplacement=False,
            fraction=0.10,
            seed=42
        )
        .toPandas()
    )

    pdf.to_csv(
        RESULTS_DIR / "reviews_per_user_sample.csv",
        index=False
    )

    plt.figure(figsize=(11, 6))

    sns.histplot(
        data=pdf,
        x="restaurant_review_count",
        bins=50,
        color="darkorange"
    )

    plt.xscale("log")

    plt.title("Distribution of Restaurant Reviews per User")
    plt.xlabel("Number of Restaurant Reviews (log scale)")
    plt.ylabel("Number of Users")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "08_reviews_per_user.png",
        dpi=300
    )

    plt.close()

    print("Reviews per user chart saved.")


# ============================================================
# 8. MOST ACTIVE USERS
# ============================================================

def analyze_most_active_users(user_activity):

    print("\nTOP 15 MOST ACTIVE USERS")
    print("=" * 60)

    top_users = (
        user_activity.select(
            "user_id",
            "name",
            "restaurant_review_count",
            "average_restaurant_rating",
            "review_count",
            "fans"
        )
        .orderBy(
            F.desc("restaurant_review_count")
        )
        .limit(15)
    )

    top_users.show(truncate=False)

    pdf = top_users.toPandas()

    pdf.to_csv(
        RESULTS_DIR / "top_15_active_users.csv",
        index=False
    )

    # Use anonymous IDs in the visualization
    pdf["user_label"] = [
        f"User {i + 1}" for i in range(len(pdf))
    ]

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=pdf,
        x="restaurant_review_count",
        y="user_label",
        color="seagreen"
    )

    plt.title("Top 15 Most Active Users")
    plt.xlabel("Number of Restaurant Reviews")
    plt.ylabel("User")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "09_top_active_users.png",
        dpi=300
    )

    plt.close()

    print("Most active users chart saved.")


# ============================================================
# 9. DISTRIBUTION OF RATINGS GIVEN BY USERS
# ============================================================

def analyze_user_ratings(reviews):

    print("\nDISTRIBUTION OF RATINGS GIVEN BY USERS")
    print("=" * 60)

    rating_distribution = (
        reviews.groupBy("stars")
        .count()
        .orderBy("stars")
    )

    rating_distribution.show()

    pdf = rating_distribution.toPandas()

    pdf.to_csv(
        RESULTS_DIR / "user_rating_distribution.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=pdf,
        x="stars",
        y="count",
        color="mediumpurple"
    )

    plt.title("Distribution of Ratings Given by Users")
    plt.xlabel("Rating")
    plt.ylabel("Number of Reviews")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "10_user_rating_distribution.png",
        dpi=300
    )

    plt.close()

    print("User rating distribution chart saved.")


# ============================================================
# 10. USER AVERAGE RATING DISTRIBUTION
# ============================================================

def analyze_average_user_ratings(user_activity):

    print("\nAVERAGE RESTAURANT RATING PER USER")
    print("=" * 60)

    pdf = (
        user_activity
        .select("average_restaurant_rating")
        .sample(
            withReplacement=False,
            fraction=0.15,
            seed=42
        )
        .toPandas()
    )

    pdf.to_csv(
        RESULTS_DIR / "average_rating_per_user_sample.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=pdf,
        x="average_restaurant_rating",
        bins=30,
        color="coral"
    )

    plt.title("Average Restaurant Rating per User")
    plt.xlabel("Average Rating Given")
    plt.ylabel("Number of Users")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "11_average_rating_per_user.png",
        dpi=300
    )

    plt.close()

    print("Average user rating chart saved.")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    sns.set_theme(style="whitegrid")

    spark = create_spark_session()

    try:

        users, reviews = load_data(spark)

        user_activity = calculate_user_activity(
            users,
            reviews
        )

        analyze_general_statistics(user_activity)

        analyze_user_activity_distribution(user_activity)

        analyze_reviews_per_user(user_activity)

        analyze_most_active_users(user_activity)

        analyze_user_ratings(reviews)

        analyze_average_user_ratings(user_activity)

        print("\n" + "=" * 60)
        print("USER EDA COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        print("\nResults saved in:", RESULTS_DIR)
        print("Charts saved in:", FIGURES_DIR)

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
