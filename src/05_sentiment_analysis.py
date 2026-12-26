
from pathlib import Path

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Tokenizer,
    StopWordsRemover,
    HashingTF,
    IDF
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


BASE_DIR = Path(__file__).resolve().parent.parent

REVIEWS_PATH = BASE_DIR / "data" / "processed" / "reviews"

MODEL_PATH = BASE_DIR / "data" / "models" / "sentiment"

RESULTS_PATH = BASE_DIR / "data" / "results"


def create_spark():

    return (
        SparkSession.builder
        .appName("YelpSentimentAnalysis")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def main():

    spark = create_spark()

    try:

        RESULTS_PATH.mkdir(parents=True, exist_ok=True)

        reviews = spark.read.parquet(str(REVIEWS_PATH))

        reviews = reviews.filter(
            F.col("text").isNotNull()
            & (F.length(F.trim("text")) > 0)
        )

        reviews = reviews.withColumn(
            "label",
            F.when(F.col("stars") <= 2, 0.0)
            .when(F.col("stars") == 3, 1.0)
            .otherwise(2.0)
        )

        reviews = reviews.select(
            "text",
            "stars",
            "label"
        )

        print("\nSENTIMENT DISTRIBUTION")

        reviews.groupBy("label").count().show()

        train, test = reviews.randomSplit(
            [0.8, 0.2],
            seed=42
        )
        train_count = train.count()
        test_count = test.count()

        tokenizer = Tokenizer(
            inputCol="text",
            outputCol="words"
        )

        remover = StopWordsRemover(
            inputCol="words",
            outputCol="filtered_words"
        )

        hashing = HashingTF(
            inputCol="filtered_words",
            outputCol="raw_features",
            numFeatures=10000
        )

        idf = IDF(
            inputCol="raw_features",
            outputCol="features"
        )

        classifier = LogisticRegression(
            featuresCol="features",
            labelCol="label",
            maxIter=20,
            regParam=0.01
        )

        pipeline = Pipeline(
            stages=[
                tokenizer,
                remover,
                hashing,
                idf,
                classifier
            ]
        )

        print("\nTraining sentiment model...")

        model = pipeline.fit(train)

        predictions = model.transform(test)

        evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="accuracy"
        )

        accuracy = evaluator.evaluate(predictions)

        f1_evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="f1"
        )

        f1 = f1_evaluator.evaluate(predictions)
        pd.DataFrame([{
            "accuracy": accuracy,
            "weighted_f1": f1,
            "train_rows": train_count,
            "test_rows": test_count,
            "label_source": "weak labels derived from star ratings"
        }]).to_csv(RESULTS_PATH / "sentiment_metrics.csv", index=False)

        print("\nSENTIMENT MODEL RESULTS")

        print("Accuracy:", accuracy)
        print("F1 Score:", f1)

        predictions.select(
            "text",
            "stars",
            "label",
            "prediction"
        ).write.mode("overwrite").parquet(
            str(RESULTS_PATH / "sentiment_predictions")
        )

        model.write().overwrite().save(str(MODEL_PATH))

        print("\nSENTIMENT PREDICTIONS")

        predictions.groupBy(
            "label",
            "prediction"
        ).count().orderBy(
            "label",
            "prediction"
        ).show()

        print("\nSENTIMENT ANALYSIS COMPLETED!")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
