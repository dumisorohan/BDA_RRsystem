
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml import Pipeline, PipelineModel


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "restaurants"
MODEL_PATH = BASE_DIR / "data" / "models" / "clustering"
RESULTS_PATH = BASE_DIR / "data" / "results"
FIGURES_PATH = BASE_DIR / "data" / "figures"


def create_spark():

    return (
        SparkSession.builder
        .appName("RestaurantClustering")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def choose_cluster_count(sample, candidate_ks=range(2, 7)):
    sample_count = sample.count()
    valid_ks = [int(k) for k in candidate_ks if 2 <= int(k) < sample_count]
    if not valid_ks:
        raise ValueError("Clustering sample is too small for k >= 2.")

    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="cluster",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean"
    )
    selection_rows = []
    for candidate_k in valid_ks:
        candidate_model = KMeans(
            k=candidate_k,
            seed=42,
            featuresCol="features",
            predictionCol="cluster"
        ).fit(sample)
        silhouette = evaluator.evaluate(candidate_model.transform(sample))
        selection_rows.append({"k": candidate_k, "silhouette": silhouette})

    best_k = max(selection_rows, key=lambda row: row["silhouette"])["k"]
    return best_k, selection_rows


def main():

    spark = create_spark()

    try:

        RESULTS_PATH.mkdir(parents=True, exist_ok=True)
        FIGURES_PATH.mkdir(parents=True, exist_ok=True)

        df = spark.read.parquet(str(DATA_PATH))

        df = (
            df
            .withColumn("stars", F.col("stars").cast("double"))
            .withColumn(
                "review_count",
                F.col("review_count").cast("double")
            )
            .withColumn(
                "log_reviews",
                F.log1p(F.col("review_count"))
            )
            .withColumn(
                "category_count",
                F.size(
                    F.split(
                        F.coalesce(F.col("categories"), F.lit("")),
                        ","
                    )
                ).cast("double")
            )
        )

        features = [
            "stars",
            "log_reviews",
            "category_count"
        ]

        df = df.na.drop(subset=features)

        assembler = VectorAssembler(
            inputCols=features,
            outputCol="raw_features"
        )

        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withMean=True,
            withStd=True
        )

        feature_model = Pipeline(stages=[assembler, scaler]).fit(df)
        featured = feature_model.transform(df).cache()
        sample = featured.sample(False, 0.15, seed=42).limit(10000).cache()
        sample_count = sample.count()
        if sample_count < 3:
            raise ValueError(
                "At least three usable restaurants are required for clustering."
            )

        best_k, selection_rows = choose_cluster_count(sample)
        print("Selected cluster count:", best_k)
        pd.DataFrame(selection_rows).to_csv(
            RESULTS_PATH / "cluster_model_selection.csv", index=False
        )

        kmeans_model = KMeans(
            k=best_k,
            seed=42,
            featuresCol="features",
            predictionCol="cluster"
        ).fit(featured)
        model = PipelineModel(stages=feature_model.stages + [kmeans_model])
        predictions = model.transform(df)

        predictions.select(
            "business_id",
            "name",
            "stars",
            "review_count",
            "cluster"
        ).write.mode("overwrite").parquet(
            str(RESULTS_PATH / "restaurant_clusters")
        )

        model.write().overwrite().save(str(MODEL_PATH))

        print("\nCLUSTER DISTRIBUTION")

        predictions.groupBy("cluster").count().show()

        print("\nCLUSTER CHARACTERISTICS")

        cluster_summary = predictions.groupBy("cluster").agg(
            F.avg("stars").alias("average_rating"),
            F.avg("review_count").alias("average_reviews"),
            F.count("*").alias("restaurants")
        ).orderBy("cluster")
        cluster_summary.show()
        cluster_summary.toPandas().to_csv(
            RESULTS_PATH / "cluster_characteristics.csv", index=False
        )

        # PCA visualization

        pca = PCA(
            k=2,
            inputCol="features",
            outputCol="pca_features"
        )

        pca_model = pca.fit(predictions)

        pca_df = pca_model.transform(predictions)

        sample = (
            pca_df.select(
                "pca_features",
                "cluster"
            )
            .sample(False, 0.15, seed=42)
            .limit(10000)
            .collect()
        )

        rows = []

        for row in sample:

            rows.append((
                float(row.pca_features[0]),
                float(row.pca_features[1]),
                int(row.cluster)
            ))

        pdf = pd.DataFrame(
            rows,
            columns=["PC1", "PC2", "cluster"]
        )

        plt.figure(figsize=(10, 7))

        for cluster in sorted(pdf["cluster"].unique()):

            subset = pdf[pdf["cluster"] == cluster]

            plt.scatter(
                subset["PC1"],
                subset["PC2"],
                label=f"Cluster {cluster}",
                alpha=0.5
            )

        plt.title("Restaurant Clustering - KMeans + PCA")
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES_PATH / "12_restaurant_clustering.png",
            dpi=300
        )

        plt.close()

        print("\nCLUSTERING COMPLETED!")

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
