
from pyspark.sql import SparkSession


def main():
    spark = (
        SparkSession.builder
        .appName("RestaurantRecommenderEDA")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    print("====================================")
    print("APACHE SPARK CONFIGURED SUCCESSFULLY")
    print("====================================")

    print("Spark version:", spark.version)

    data = [
        (1, "Restaurant A", 4.5),
        (2, "Restaurant B", 3.8),
        (3, "Restaurant C", 4.9)
    ]

    columns = ["business_id", "name", "stars"]

    df = spark.createDataFrame(data, columns)

    df.show()

    print("Number of rows:", df.count())

    spark.stop()


if __name__ == "__main__":
    main()
