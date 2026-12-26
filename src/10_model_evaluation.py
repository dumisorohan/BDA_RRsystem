
from pathlib import Path

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml.evaluation import RegressionEvaluator


BASE_DIR = Path(__file__).resolve().parent.parent

ALS_PREDICTIONS = (
    BASE_DIR / "data" / "results" / "als_predictions"
)
TEST_INTERACTIONS = BASE_DIR / "data" / "processed" / "test_interactions"
TRAIN_INTERACTIONS = BASE_DIR / "data" / "processed" / "train_interactions"
RECOMMENDATION_PATHS = {
    "Popularity": BASE_DIR / "data" / "recommendations" / "popularity",
    "Content-based": (
        BASE_DIR / "data" / "recommendations" / "content_based"
    ),
    "ALS": (
        BASE_DIR / "data" / "recommendations" / "collaborative"
        / "top_recommendations"
    ),
    "Hybrid": BASE_DIR / "data" / "recommendations" / "hybrid"
}

OUTPUT_DIR = BASE_DIR / "data" / "results"


def create_spark():

    return (
        SparkSession.builder
        .appName("RecommendationModelEvaluation")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def evaluate_regression(predictions):

    print("\nREGRESSION METRICS")

    rmse_evaluator = RegressionEvaluator(
        labelCol="rating",
        predictionCol="prediction",
        metricName="rmse"
    )

    mae_evaluator = RegressionEvaluator(
        labelCol="rating",
        predictionCol="prediction",
        metricName="mae"
    )

    rmse = rmse_evaluator.evaluate(predictions)

    mae = mae_evaluator.evaluate(predictions)

    print("RMSE:", rmse)
    print("MAE:", mae)

    return rmse, mae


def _mean_ranking_metrics(relevant_users, recommendation_counts, hits, k):
    metrics = (
        relevant_users
        .join(recommendation_counts, on="user_id", how="left")
        .join(hits, on="user_id", how="left")
        .fillna({"recommended": 0, "hit_count": 0, "dcg": 0.0})
        .withColumn(
            "precision_at_k", F.col("hit_count") / F.lit(float(k))
        )
        .withColumn(
            "recall_at_k",
            F.col("hit_count") / F.col("total_relevant")
        )
    )
    ideal = metrics.withColumn(
        "ideal_dcg",
        F.expr(
            f"""
            aggregate(
                sequence(1, least(total_relevant, {int(k)})),
                cast(0.0 as double),
                (acc, position) -> acc + 1.0 / log2(position + 1)
            )
            """
        )
    )
    results = ideal.withColumn(
        "ndcg_at_k", F.col("dcg") / F.col("ideal_dcg")
    ).agg(
        F.avg("precision_at_k").alias("precision_at_k"),
        F.avg("recall_at_k").alias("recall_at_k"),
        F.avg("ndcg_at_k").alias("ndcg_at_k")
    ).first()
    return {
        "precision_at_k": float(results["precision_at_k"]),
        "recall_at_k": float(results["recall_at_k"]),
        "ndcg_at_k": float(results["ndcg_at_k"])
    }


def evaluate_recommendation_list(recommendations, heldout, k=10):
    relevant = heldout.filter(F.col("rating") >= 4).select(
        "user_id", "business_id"
    )
    relevant_users = relevant.groupBy("user_id").agg(
        F.countDistinct("business_id").alias("total_relevant")
    )
    if not relevant_users.limit(1).count():
        raise ValueError("The held-out set contains no relevant interactions.")

    ranked = (
        recommendations
        .filter(F.col("rank") <= k)
        .select("user_id", "business_id", "rank")
        .dropDuplicates(["user_id", "business_id"])
    )
    recommendation_counts = ranked.groupBy("user_id").agg(
        F.count("*").alias("recommended")
    )
    hits = (
        ranked.join(relevant, ["user_id", "business_id"], "inner")
        .groupBy("user_id")
        .agg(
            F.count("*").alias("hit_count"),
            F.sum(1.0 / F.log2(F.col("rank") + 1)).alias("dcg")
        )
    )
    return _mean_ranking_metrics(
        relevant_users, recommendation_counts, hits, k
    )


def evaluate_global_recommendations(
    recommendations,
    heldout,
    training_interactions,
    k=10,
    candidate_pool=100
):
    relevant = heldout.filter(F.col("rating") >= 4).select(
        "user_id", "business_id"
    )
    relevant_users = relevant.groupBy("user_id").agg(
        F.countDistinct("business_id").alias("total_relevant")
    )
    if not relevant_users.limit(1).count():
        raise ValueError("The held-out set contains no relevant interactions.")

    top_rows = (
        recommendations
        .orderBy(F.desc("popularity_score"), F.asc("business_id"))
        .limit(candidate_pool)
        .select("business_id")
        .collect()
    )
    if not top_rows:
        raise ValueError("The popularity model returned no restaurants.")
    top_k = recommendations.sparkSession.createDataFrame(
        [
            (row.business_id, rank)
            for rank, row in enumerate(top_rows, start=1)
        ],
        ["business_id", "global_rank"]
    )

    seen_ranks = (
        training_interactions.select("user_id", "business_id")
        .join(top_k, on="business_id", how="inner")
        .groupBy("user_id")
        .agg(F.collect_list("global_rank").alias("seen_ranks"))
    )
    relevant_recommendations = (
        relevant.join(top_k, on="business_id", how="inner")
        .join(seen_ranks, on="user_id", how="left")
        .withColumn(
            "seen_ranks",
            F.coalesce(
                F.col("seen_ranks"),
                F.array().cast("array<long>")
            )
        )
        .withColumn(
            "effective_rank",
            F.col("global_rank")
            - F.expr(
                "size(filter(seen_ranks, seen_rank -> seen_rank < global_rank))"
            )
        )
    )
    hits = (
        relevant_recommendations
        .filter(F.col("effective_rank") <= k)
        .groupBy("user_id")
        .agg(
            F.count("*").alias("hit_count"),
            F.sum(1.0 / F.log2(F.col("effective_rank") + 1)).alias("dcg")
        )
    )
    recommendation_counts = relevant_users.select("user_id").withColumn(
        "recommended", F.lit(k)
    )
    return _mean_ranking_metrics(
        relevant_users, recommendation_counts, hits, k
    )


def main():
    spark = create_spark()
    try:
        required_paths = [
            TRAIN_INTERACTIONS, TEST_INTERACTIONS, ALS_PREDICTIONS
        ]
        required_paths.extend(RECOMMENDATION_PATHS.values())
        missing_paths = [path for path in required_paths if not path.exists()]
        if missing_paths:
            missing = "\n".join(str(path) for path in missing_paths)
            raise FileNotFoundError(
                "Evaluation inputs are missing; run all model stages first:\n"
                + missing
            )

        heldout = spark.read.parquet(str(TEST_INTERACTIONS)).select(
            "user_id", "business_id", "rating"
        )
        training_interactions = spark.read.parquet(
            str(TRAIN_INTERACTIONS)
        ).select("user_id", "business_id")
        test_count = heldout.count()
        als_predictions = spark.read.parquet(str(ALS_PREDICTIONS)).dropna(
            subset=["prediction", "rating"]
        )
        prediction_count = als_predictions.count()
        rmse, mae = evaluate_regression(als_predictions)

        rows = []
        for model_name, path in RECOMMENDATION_PATHS.items():
            recommendations = spark.read.parquet(str(path))
            if model_name == "Popularity":
                ranking = evaluate_global_recommendations(
                    recommendations,
                    heldout,
                    training_interactions,
                    k=10
                )
            else:
                ranking = evaluate_recommendation_list(
                    recommendations, heldout, k=10
                )
            rows.append({
                "model": model_name,
                "RMSE": rmse if model_name == "ALS" else None,
                "MAE": mae if model_name == "ALS" else None,
                "Precision@10": ranking["precision_at_k"],
                "Recall@10": ranking["recall_at_k"],
                "NDCG@10": ranking["ndcg_at_k"],
                "test_interactions": test_count,
                "ALS_prediction_coverage": (
                    prediction_count / test_count if test_count else 0.0
                ) if model_name == "ALS" else None
            })

        result = pd.DataFrame(rows)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        result.to_csv(OUTPUT_DIR / "model_evaluation.csv", index=False)
        print("\nFINAL EVALUATION")
        print(result.to_string(index=False))
        print("\nMODEL EVALUATION COMPLETED!")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
