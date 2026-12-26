
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


BASE_DIR = Path(__file__).resolve().parent.parent

USERS_PATH = BASE_DIR / "data" / "processed" / "users"
REVIEWS_PATH = BASE_DIR / "data" / "processed" / "reviews"


spark = (
    SparkSession.builder
    .appName("CheckUserDuplicates")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

try:

    users = spark.read.parquet(str(USERS_PATH))
    reviews = spark.read.parquet(str(REVIEWS_PATH))

    print("\n1. BASIC COUNTS")
    print("=" * 50)

    print("User records:", users.count())
    print("Distinct user IDs:", users.select("user_id").distinct().count())

    print("Review records:", reviews.count())
    print("Distinct review user IDs:",
          reviews.select("user_id").distinct().count())

    print("\n2. DUPLICATE USER IDS")
    print("=" * 50)

    duplicates = (
        users.groupBy("user_id")
        .count()
        .filter(F.col("count") > 1)
    )

    print("Number of duplicated user IDs:", duplicates.count())

    duplicates.show(20, truncate=False)

    print("\n3. USER ACTIVITY COUNT")
    print("=" * 50)

    activity = (
        reviews.groupBy("user_id")
        .agg(F.count("*").alias("review_count"))
    )

    print("Distinct users with reviews:", activity.count())

    print("\n4. JOIN VALIDATION")
    print("=" * 50)

    joined = activity.join(
        users,
        on="user_id",
        how="left"
    )

    print("Rows after join:", joined.count())

    print("Users without profile:",
          joined.filter(F.col("name").isNull()).count())

    print("\n5. DUPLICATE PROFILE EXAMPLES")
    print("=" * 50)

    duplicates.show(10, truncate=False)

finally:

    spark.stop()
