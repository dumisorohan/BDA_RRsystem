import csv
import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = BASE_DIR / "data" / "results" / "data_quality_report.csv"


def profile_dataset(name: str, dataframe: DataFrame, id_columns):
    if isinstance(id_columns, str):
        id_columns = [id_columns]
    else:
        id_columns = list(id_columns)
    missing_ids = sorted(set(id_columns) - set(dataframe.columns))
    if missing_ids:
        raise ValueError(
            f"{name} is missing required ID columns: "
            + ", ".join(missing_ids)
        )

    null_expressions = [
        F.sum(F.when(F.col(column).isNull(), 1).otherwise(0)).alias(
            f"null_{index}"
        )
        for index, column in enumerate(dataframe.columns)
    ]
    id_null = F.col(id_columns[0]).isNull()
    for column in id_columns[1:]:
        id_null = id_null | F.col(column).isNull()
    aggregate = dataframe.agg(
        F.count("*").alias("row_count"),
        F.sum(F.when(id_null, 1).otherwise(0)).alias("null_id_rows"),
        *null_expressions
    ).first().asDict()
    null_counts = {
        column: int(aggregate[f"null_{index}"] or 0)
        for index, column in enumerate(dataframe.columns)
        if aggregate[f"null_{index}"]
    }
    duplicate_ids = (
        dataframe.groupBy(*id_columns)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    rating_column = "stars" if "stars" in dataframe.columns else "rating"
    invalid_ratings = 0
    if rating_column in dataframe.columns:
        rating = F.col(rating_column).cast("double")
        invalid_ratings = dataframe.filter(
            rating.isNull() | ~rating.between(1, 5)
        ).count()

    return {
        "dataset": name,
        "row_count": int(aggregate["row_count"]),
        "column_count": len(dataframe.columns),
        "null_id_row_count": int(aggregate["null_id_rows"] or 0),
        "duplicate_id_count": int(duplicate_ids),
        "invalid_rating_count": int(invalid_ratings),
        "null_counts": json.dumps(null_counts, sort_keys=True)
    }


def write_quality_report(rows, output_path=OUTPUT_PATH):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "row_count",
        "column_count",
        "null_id_row_count",
        "duplicate_id_count",
        "invalid_rating_count",
        "null_counts"
    ]
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    spark = (
        SparkSession.builder
        .appName("YelpDataQuality")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    try:
        dataset_specs = [
            ("restaurants", "restaurants", "business_id"),
            ("reviews", "reviews", "review_id"),
            ("users", "users", "user_id")
        ]
        report = []
        for name, folder, id_column in dataset_specs:
            path = DATA_DIR / folder
            if not path.exists():
                raise FileNotFoundError(
                    f"Processed {name} dataset not found at {path}. "
                    "Run src/02_data_cleaning.py first."
                )
            dataframe = spark.read.parquet(str(path))
            report.append(profile_dataset(name, dataframe, id_column))

        train_path = DATA_DIR / "train_interactions"
        test_path = DATA_DIR / "test_interactions"
        if train_path.exists() and test_path.exists():
            train = spark.read.parquet(str(train_path))
            test = spark.read.parquet(str(test_path))
            overlap = (
                train.select("user_id", "business_id")
                .join(test.select("user_id", "business_id"),
                      ["user_id", "business_id"], "inner")
                .limit(1)
                .count()
            )
            if overlap:
                raise ValueError(
                    "The training and test partitions contain duplicate "
                    "user-restaurant interactions."
                )
            report.append(
                profile_dataset(
                    "train_interactions", train, ["user_id", "business_id"]
                )
            )
            report.append(
                profile_dataset(
                    "test_interactions", test, ["user_id", "business_id"]
                )
            )

        write_quality_report(report)
        for row in report:
            print(
                f"{row['dataset']}: {row['row_count']:,} rows, "
                f"{row['duplicate_id_count']:,} duplicate IDs, "
                f"{row['invalid_rating_count']:,} invalid ratings"
            )
        failed_datasets = [
            row["dataset"] for row in report
            if not row["row_count"]
            or row["null_id_row_count"]
            or row["duplicate_id_count"]
            or row["invalid_rating_count"]
        ]
        if failed_datasets:
            raise ValueError(
                "Data quality checks failed for: "
                + ", ".join(failed_datasets)
            )
        print(f"Quality report saved to {OUTPUT_PATH}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()