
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

DATA_PATH = BASE_DIR / "data" / "processed" / "restaurants"

RESULTS_DIR = BASE_DIR / "data" / "results"
FIGURES_DIR = BASE_DIR / "data" / "figures"


# Create output folders if they do not exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SPARK SESSION
# ============================================================

def create_spark_session():

    return (
        SparkSession.builder
        .appName("YelpRestaurantEDA")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_restaurants(spark):

    print("\nLoading cleaned restaurant data...")

    df = spark.read.parquet(str(DATA_PATH))

    print("Restaurants loaded:", df.count())

    return df


# ============================================================
# 4. GENERAL STATISTICS
# ============================================================

def calculate_general_statistics(df):

    print("\nGENERAL RESTAURANT STATISTICS")
    print("=" * 60)

    stats = df.agg(
        F.count("*").alias("total_restaurants"),
        F.avg("stars").alias("average_rating"),
        F.min("stars").alias("minimum_rating"),
        F.max("stars").alias("maximum_rating"),
        F.avg("review_count").alias("average_reviews"),
        F.min("review_count").alias("minimum_reviews"),
        F.max("review_count").alias("maximum_reviews"),
        F.sum("review_count").alias("total_reviews")
    ).first()

    for column in stats.asDict():

        print(f"{column}: {stats[column]}")

    result = pd.DataFrame([stats.asDict()])

    result.to_csv(
        RESULTS_DIR / "restaurant_general_statistics.csv",
        index=False
    )

    return stats


# ============================================================
# 5. RATING DISTRIBUTION
# ============================================================

def analyze_rating_distribution(df):

    print("\nRATING DISTRIBUTION")
    print("=" * 60)

    rating_distribution = (
        df.groupBy("stars")
        .count()
        .orderBy("stars")
    )

    rating_distribution.show()

    pdf = rating_distribution.toPandas()

    pdf.to_csv(
        RESULTS_DIR / "restaurant_rating_distribution.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=pdf,
        x="stars",
        y="count",
        color="steelblue"
    )

    plt.title("Distribution of Restaurant Ratings")
    plt.xlabel("Average Rating")
    plt.ylabel("Number of Restaurants")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "01_restaurant_rating_distribution.png",
        dpi=300
    )

    plt.close()

    print("Rating distribution chart saved.")


# ============================================================
# 6. MOST POPULAR RESTAURANTS
# ============================================================

def analyze_popular_restaurants(df):

    print("\nTOP 10 MOST POPULAR RESTAURANTS")
    print("=" * 60)

    top_restaurants = (
        df.select(
            "name",
            "city",
            "state",
            "stars",
            "review_count"
        )
        .orderBy(
            F.desc("review_count")
        )
        .limit(10)
    )

    top_restaurants.show(truncate=False)

    pdf = top_restaurants.toPandas()

    pdf.to_csv(
        RESULTS_DIR / "top_10_restaurants.csv",
        index=False
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=pdf,
        x="review_count",
        y="name",
        color="darkorange"
    )

    plt.title("Top 10 Most Reviewed Restaurants")
    plt.xlabel("Number of Reviews")
    plt.ylabel("Restaurant")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "02_top_10_restaurants.png",
        dpi=300
    )

    plt.close()

    print("Popular restaurants chart saved.")


# ============================================================
# 7. RESTAURANT CATEGORIES
# ============================================================

def analyze_restaurant_categories(df):

    print("\nMOST FREQUENT RESTAURANT CATEGORIES")
    print("=" * 60)

    categories = (
        df.filter(F.col("categories").isNotNull())
        .withColumn(
            "category",
            F.explode(
                F.split(F.col("categories"), ",")
            )
        )
        .withColumn(
            "category",
            F.trim(F.col("category"))
        )
        .filter(
            (F.col("category") != "")
            & (F.col("category") != "Restaurants")
        )
        .groupBy("category")
        .count()
        .orderBy(F.desc("count"))
        .limit(15)
    )

    categories.show(truncate=False)

    pdf = categories.toPandas()

    pdf.to_csv(
        RESULTS_DIR / "top_15_restaurant_categories.csv",
        index=False
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=pdf,
        x="count",
        y="category",
        color="seagreen"
    )

    plt.title("Top 15 Restaurant Categories")
    plt.xlabel("Number of Restaurants")
    plt.ylabel("Category")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "03_restaurant_categories.png",
        dpi=300
    )

    plt.close()

    print("Restaurant categories chart saved.")


# ============================================================
# 8. RATING VS REVIEW COUNT
# ============================================================

def analyze_rating_vs_reviews(df):

    print("\nRELATION BETWEEN RATING AND REVIEW COUNT")
    print("=" * 60)

    correlation = df.stat.corr(
        "stars",
        "review_count"
    )

    print("Pearson correlation:", correlation)

    pdf = (
        df.select(
            "stars",
            "review_count"
        )
        .sample(
            withReplacement=False,
            fraction=0.25,
            seed=42
        )
        .toPandas()
    )

    pdf.to_csv(
        RESULTS_DIR / "rating_vs_reviews_sample.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=pdf,
        x="review_count",
        y="stars",
        alpha=0.35,
        s=20
    )

    plt.title("Restaurant Rating vs Number of Reviews")
    plt.xlabel("Number of Reviews")
    plt.ylabel("Average Rating")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "04_rating_vs_reviews.png",
        dpi=300
    )

    plt.close()

    print("Correlation chart saved.")


# ============================================================
# 9. RESTAURANT DISTRIBUTION BY CITY
# ============================================================

def analyze_restaurants_by_city(df):

    print("\nTOP 15 CITIES BY NUMBER OF RESTAURANTS")
    print("=" * 60)

    cities = (
        df.filter(
            F.col("city").isNotNull()
        )
        .groupBy("city", "state")
        .count()
        .orderBy(F.desc("count"))
        .limit(15)
    )

    cities.show(truncate=False)

    pdf = cities.toPandas()

    pdf["location"] = (
        pdf["city"] + ", " + pdf["state"]
    )

    pdf.to_csv(
        RESULTS_DIR / "top_15_cities.csv",
        index=False
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=pdf,
        x="count",
        y="location",
        color="mediumpurple"
    )

    plt.title("Top 15 Cities by Number of Restaurants")
    plt.xlabel("Number of Restaurants")
    plt.ylabel("City")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "05_restaurants_by_city.png",
        dpi=300
    )

    plt.close()

    print("City distribution chart saved.")


# ============================================================
# 10. GEOGRAPHICAL DISTRIBUTION
# ============================================================

def analyze_geographical_distribution(df):

    print("\nGEOGRAPHICAL DISTRIBUTION")

    geo_df = (
        df.filter(
            F.col("latitude").isNotNull()
            & F.col("longitude").isNotNull()
        )
        .sample(
            withReplacement=False,
            fraction=0.15,
            seed=42
        )
        .select(
            "latitude",
            "longitude"
        )
    )

    pdf = geo_df.toPandas()

    pdf.to_csv(
        RESULTS_DIR / "restaurant_geographical_sample.csv",
        index=False
    )

    plt.figure(figsize=(12, 8))

    plt.scatter(
        pdf["longitude"],
        pdf["latitude"],
        s=3,
        alpha=0.3,
        color="darkred"
    )

    plt.title("Geographical Distribution of Restaurants")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "06_restaurant_geographical_distribution.png",
        dpi=300
    )

    plt.close()

    print("Geographical distribution chart saved.")


# ============================================================
# 11. MAIN
# ============================================================

def main():

    sns.set_theme(style="whitegrid")

    spark = create_spark_session()

    try:

        restaurants = load_restaurants(spark)

        calculate_general_statistics(restaurants)

        analyze_rating_distribution(restaurants)

        analyze_popular_restaurants(restaurants)

        analyze_restaurant_categories(restaurants)

        analyze_rating_vs_reviews(restaurants)

        analyze_restaurants_by_city(restaurants)

        analyze_geographical_distribution(restaurants)

        print("\n" + "=" * 60)
        print("RESTAURANT EDA COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        print("\nResults saved in:", RESULTS_DIR)
        print("Charts saved in:", FIGURES_DIR)

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
