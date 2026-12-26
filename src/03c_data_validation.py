
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"


def main():

    spark = (
        SparkSession.builder
        .appName("YelpDataValidation")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

    try:

        restaurants = spark.read.parquet(
            str(DATA_DIR / "restaurants")
        )

        reviews = spark.read.parquet(
            str(DATA_DIR / "reviews")
        )

        users = spark.read.parquet(
            str(DATA_DIR / "users")
        )

        print("\nDATASET COUNTS")

        print("Restaurants:", restaurants.count())
        print("Reviews:", reviews.count())
        print("Users:", users.count())

        print("\nDUPLICATE CHECK")

        for df, column in [
            (restaurants, "business_id"),
            (reviews, "review_id"),
            (users, "user_id")
        ]:

            duplicates = (
                df.groupBy(column)
                .count()
                .filter(F.col("count") > 1)
                .count()
            )

            print(column, "duplicates:", duplicates)

        print("\nMISSING VALUES")

        for name, df in [
            ("restaurants", restaurants),
            ("reviews", reviews),
            ("users", users)
        ]:

            print("\n", name)

            for column in df.columns:

                missing = df.filter(
                    F.col(column).isNull()
                ).count()

                if missing > 0:

                    print(column, "missing:", missing)

        print("\nINTERACTION STATISTICS")

        activity = reviews.groupBy(
            "user_id"
        ).count()

        print("Active users:", activity.count())

        activity.select(
            F.avg("count").alias("average"),
            F.min("count").alias("minimum"),
            F.max("count").alias("maximum")
        ).show()

        print("\nRATING DISTRIBUTION")

        reviews.groupBy("stars").count().orderBy(
            "stars"
        ).show()

        print("\nVALIDATION COMPLETED!")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
