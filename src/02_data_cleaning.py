
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


# ============================================================
# 2. SPARK SESSION
# ============================================================

def create_spark_session():

    return (
        SparkSession.builder
        .appName("YelpDataCleaning")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data(spark):

    print("\nLoading Yelp datasets...")

    businesses = spark.read.json(
        str(RAW_DIR / "yelp_academic_dataset_business.json")
    )

    reviews = spark.read.json(
        str(RAW_DIR / "yelp_academic_dataset_review.json")
    )

    users = spark.read.json(
        str(RAW_DIR / "yelp_academic_dataset_user.json")
    )

    return businesses, reviews, users


# ============================================================
# 4. DISPLAY INITIAL STATISTICS
# ============================================================

def show_initial_statistics(businesses, reviews, users):

    print("\nINITIAL DATASET STATISTICS")
    print("=" * 50)

    print("Businesses:", businesses.count())
    print("Reviews:", reviews.count())
    print("Users:", users.count())


# ============================================================
# 5. FILTER RESTAURANTS
# ============================================================

def filter_restaurants(businesses):

    print("\nFiltering restaurants...")

    # Transform categories into an array
    businesses = businesses.withColumn(
        "category_array",
        F.split(F.col("categories"), ",")
    )

    # Remove spaces around category names
    businesses = businesses.withColumn(
        "category_array",
        F.transform(
            F.col("category_array"),
            lambda x: F.trim(x)
        )
    )

    # Keep only businesses having Restaurants as a category
    restaurants = businesses.filter(
        F.array_contains(
            F.col("category_array"),
            "Restaurants"
        )
    )

    # Remove temporary column
    restaurants = restaurants.drop("category_array")

    print("Restaurants found:", restaurants.count())

    return restaurants


# ============================================================
# 6. CLEAN BUSINESS DATA
# ============================================================

def clean_businesses(restaurants):

    print("\nCleaning restaurant data...")

    initial_count = restaurants.count()

    # Remove duplicated business IDs
    restaurants = restaurants.dropDuplicates(
        ["business_id"]
    )

    # Remove records without essential identifiers
    restaurants = restaurants.filter(
        F.col("business_id").isNotNull()
    )

    # Remove records without restaurant names
    restaurants = restaurants.filter(
        F.col("name").isNotNull()
        & (F.trim(F.col("name")) != "")
    )

    # Remove invalid ratings
    restaurants = restaurants.filter(
        F.col("stars").between(1, 5)
    )

    # Remove negative review counts
    restaurants = restaurants.filter(
        F.col("review_count") >= 0
    )

    # Add a normalized rating column
    restaurants = restaurants.withColumn(
        "stars",
        F.col("stars").cast("double")
    )

    final_count = restaurants.count()

    print("Initial restaurants:", initial_count)
    print("Clean restaurants:", final_count)
    print("Removed records:", initial_count - final_count)

    return restaurants


# ============================================================
# 7. CLEAN REVIEW DATA
# ============================================================

def clean_reviews(reviews, restaurants):

    print("\nCleaning review data...")

    initial_count = reviews.count()

    # Remove duplicate review IDs
    reviews = reviews.dropDuplicates(
        ["review_id"]
    )

    # Remove records with missing identifiers
    reviews = reviews.filter(
        F.col("review_id").isNotNull()
        & F.col("user_id").isNotNull()
        & F.col("business_id").isNotNull()
    )

    # Keep only reviews belonging to restaurants
    restaurant_ids = restaurants.select("business_id")

    reviews = reviews.join(
        restaurant_ids,
        on="business_id",
        how="left_semi"
    )

    # Keep valid rating values
    reviews = reviews.filter(
        F.col("stars").between(1, 5)
    )

    # Remove empty review texts
    reviews = reviews.filter(
        F.col("text").isNotNull()
        & (F.length(F.trim(F.col("text"))) > 0)
    )

    # Convert date to timestamp
    reviews = reviews.withColumn(
        "date",
        F.to_timestamp("date")
    )

    # Remove records with invalid dates
    reviews = reviews.filter(
        F.col("date").isNotNull()
    )

    final_count = reviews.count()

    print("Initial reviews:", initial_count)
    print("Clean reviews:", final_count)
    print("Removed records:", initial_count - final_count)

    return reviews


# ============================================================
# 8. CLEAN USER DATA
# ============================================================

def clean_users(users, reviews):

    print("\nCleaning user data...")

    initial_count = users.count()

    # Remove duplicated user IDs
    users = users.dropDuplicates(["user_id"])

    # Remove missing user identifiers
    users = users.filter(
        F.col("user_id").isNotNull()
    )

    # Keep users who have at least one restaurant review
    active_user_ids = reviews.select("user_id").distinct()

    users = users.join(
        active_user_ids,
        on="user_id",
        how="left_semi"
    )

    final_count = users.count()

    print("Initial users:", initial_count)
    print("Users with restaurant reviews:", final_count)
    print("Removed records:", initial_count - final_count)

    return users


# ============================================================
# 9. SAVE PROCESSED DATA
# ============================================================

def save_data(df, folder_name):

    output_path = PROCESSED_DIR / folder_name

    df.write.mode("overwrite").parquet(
        str(output_path)
    )

    print("Saved:", output_path)


# ============================================================
# 10. MAIN
# ============================================================

def main():

    spark = create_spark_session()

    try:

        businesses, reviews, users = load_data(spark)

        show_initial_statistics(
            businesses,
            reviews,
            users
        )

        restaurants = filter_restaurants(businesses)

        restaurants = clean_businesses(restaurants)

        clean_review_data = clean_reviews(
            reviews,
            restaurants
        )

        clean_user_data = clean_users(
            users,
            clean_review_data
        )

        print("\nSaving cleaned datasets...")

        save_data(restaurants, "restaurants")
        save_data(clean_review_data, "reviews")
        save_data(clean_user_data, "users")

        print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
