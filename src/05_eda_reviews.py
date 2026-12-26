import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

if not Path(os.environ.get("PYSPARK_PYTHON", "")).is_file():
    os.environ["PYSPARK_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent
REVIEWS_PATH = BASE_DIR / "data" / "processed" / "reviews"
RESULTS_DIR = BASE_DIR / "data" / "results"
FIGURES_DIR = BASE_DIR / "data" / "figures"

MAX_PLOT_ROWS = 100_000
REQUIRED_COLUMNS = {"stars", "date", "text"}


def create_spark_session():
    return (
        SparkSession.builder
        .appName("YelpReviewsEDA")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def load_reviews(spark):
    if not REVIEWS_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned review data not found at {REVIEWS_PATH}. "
            "Run src/02_data_cleaning.py first."
        )

    reviews = spark.read.parquet(str(REVIEWS_PATH))
    return prepare_reviews(reviews)


def prepare_reviews(reviews):
    missing_columns = sorted(REQUIRED_COLUMNS - set(reviews.columns))
    if missing_columns:
        raise ValueError(
            "Review data is missing required columns: "
            + ", ".join(missing_columns)
        )

    return (
        reviews
        .withColumn("stars", F.col("stars").cast("double"))
        .withColumn("date", F.to_timestamp(F.col("date")))
        .withColumn(
            "text_length",
            F.length(F.trim(F.coalesce(F.col("text"), F.lit(""))))
        )
        .withColumn("review_year", F.year(F.col("date")))
        .withColumn("review_month", F.date_format(F.col("date"), "yyyy-MM"))
    )


def calculate_general_statistics(reviews):
    return reviews.agg(
        F.count("*").alias("total_reviews"),
        F.avg("stars").alias("average_rating"),
        F.min("stars").alias("minimum_rating"),
        F.max("stars").alias("maximum_rating"),
        F.avg("text_length").alias("average_text_length"),
        F.count(F.when(F.col("text").isNull(), True)).alias(
            "reviews_with_missing_text"
        ),
        F.count(F.when(F.col("date").isNull(), True)).alias(
            "reviews_with_invalid_date"
        )
    )


def calculate_text_statistics(reviews):
    return reviews.agg(
        F.min("text_length").alias("minimum_text_length"),
        F.expr("percentile_approx(text_length, 0.5)").alias(
            "median_text_length"
        ),
        F.avg("text_length").alias("average_text_length"),
        F.max("text_length").alias("maximum_text_length"),
        F.count(
            F.when(
                F.col("text").isNull()
                | (F.length(F.trim(F.col("text"))) == 0),
                True
            )
        ).alias("empty_or_missing_text")
    )


def rating_distribution(reviews):
    return (
        reviews
        .filter(F.col("stars").between(1, 5))
        .groupBy("stars")
        .count()
        .orderBy("stars")
    )


def reviews_per_year(reviews):
    return (
        reviews
        .filter(F.col("review_year").isNotNull())
        .groupBy("review_year")
        .count()
        .orderBy("review_year")
    )


def reviews_per_month(reviews):
    return (
        reviews
        .filter(F.col("review_month").isNotNull())
        .groupBy("review_month")
        .count()
        .orderBy("review_month")
    )


def _save_empty_chart(message, output_path):
    plt.figure(figsize=(10, 6))
    plt.text(0.5, 0.5, message, ha="center", va="center")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _save_distribution_chart(pdf, x_column, title, xlabel, output_path,
                             rotate=0):
    if pdf.empty:
        _save_empty_chart("No valid data available", output_path)
        return

    plt.figure(figsize=(12, 6))
    sns.barplot(data=pdf, x=x_column, y="count", color="steelblue")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=rotate)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_review_length_distribution(reviews):
    sampled_reviews = (
        reviews.select("text")
        .sample(withReplacement=False, fraction=0.02, seed=42)
        .limit(MAX_PLOT_ROWS)
    )

    text_length = F.length(
        F.trim(F.coalesce(F.col("text"), F.lit("")))
    ).alias("text_length")
    sample = sampled_reviews.select(text_length).toPandas()

    if sample.empty:
        sample = (
            reviews.select("text")
            .limit(MAX_PLOT_ROWS)
            .select(text_length)
            .toPandas()
        )

    sample.to_csv(RESULTS_DIR / "review_length_sample.csv", index=False)

    if sample.empty:
        _save_empty_chart(
            "No review text available",
            FIGURES_DIR / "14_review_text_length.png"
        )
        return

    plt.figure(figsize=(11, 6))
    sns.histplot(data=sample, x="text_length", bins=50, color="darkorange")
    plt.title("Distribution of Review Text Length")
    plt.xlabel("Review Text Length (characters)")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "14_review_text_length.png", dpi=300)
    plt.close()


def main():
    sns.set_theme(style="whitegrid")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()
    try:
        reviews = load_reviews(spark)

        general_statistics = calculate_general_statistics(reviews)
        general_pdf = general_statistics.toPandas()
        general_pdf.to_csv(
            RESULTS_DIR / "review_general_statistics.csv",
            index=False
        )
        print("\nGENERAL REVIEW STATISTICS")
        print(general_pdf.to_string(index=False))

        text_statistics = calculate_text_statistics(reviews).toPandas()
        text_statistics.to_csv(
            RESULTS_DIR / "review_text_statistics.csv",
            index=False
        )

        ratings = rating_distribution(reviews).toPandas()
        ratings.to_csv(
            RESULTS_DIR / "review_rating_distribution.csv",
            index=False
        )
        _save_distribution_chart(
            ratings,
            "stars",
            "Distribution of Review Ratings",
            "Rating",
            FIGURES_DIR / "15_review_rating_distribution.png"
        )

        yearly_reviews = reviews_per_year(reviews).toPandas()
        yearly_reviews.to_csv(RESULTS_DIR / "reviews_per_year.csv", index=False)
        _save_distribution_chart(
            yearly_reviews,
            "review_year",
            "Reviews per Year",
            "Year",
            FIGURES_DIR / "12_reviews_per_year.png"
        )

        monthly_reviews = reviews_per_month(reviews).toPandas()
        monthly_reviews.to_csv(
            RESULTS_DIR / "reviews_per_month.csv",
            index=False
        )
        _save_distribution_chart(
            monthly_reviews,
            "review_month",
            "Reviews per Month",
            "Month",
            FIGURES_DIR / "13_reviews_per_month.png",
            rotate=90
        )

        _plot_review_length_distribution(reviews)

        print("\nREVIEW EDA COMPLETED SUCCESSFULLY!")
        print("Results saved in:", RESULTS_DIR)
        print("Charts saved in:", FIGURES_DIR)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()