
from pathlib import Path
from pyspark.sql import SparkSession


# Calea principala a proiectului
BASE_DIR = Path(__file__).resolve().parent.parent

# Directorul cu datele originale
DATA_DIR = BASE_DIR / "data" / "raw"


def create_spark_session():

    return (
        SparkSession.builder
        .appName("YelpDataInspection")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def inspect_file(spark, filename):

    file_path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print("INSPECTING:", filename)
    print("=" * 60)

    if not file_path.exists():
        print("ERROR: File not found:", file_path)
        return

    # Citirea fisierului JSON
    df = spark.read.json(str(file_path))

    print("\nSCHEMA:")
    df.printSchema()

    print("\nFIRST 5 RECORDS:")
    df.show(5, truncate=60, vertical=False)

    print("\nNUMBER OF COLUMNS:")
    print(len(df.columns))

    print("\nCOLUMN NAMES:")
    print(df.columns)


def main():

    spark = create_spark_session()

    files = [
        "yelp_academic_dataset_business.json",
        "yelp_academic_dataset_review.json",
        "yelp_academic_dataset_user.json"
    ]

    for filename in files:
        inspect_file(spark, filename)

    spark.stop()


if __name__ == "__main__":
    main()
