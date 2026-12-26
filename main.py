import argparse
import os
from pathlib import Path
import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
PIPELINE = [
    ("clean", "02_data_cleaning.py"),
    ("split", "02b_interaction_split.py"),
    ("data-quality", "06_data_quality.py"),
    ("eda-restaurants", "03_eda_restaurants.py"),
    ("eda-users", "04_eda_users.py"),
    ("eda-reviews", "05_eda_reviews.py"),
    ("clustering", "04_restaurant_clustering.py"),
    ("sentiment", "05_sentiment_analysis.py"),
    ("popularity", "06_popularity_recommender.py"),
    ("content-based", "07_content_based_recommender.py"),
    ("als", "08_collaborative_filtering.py"),
    ("hybrid", "09_hybrid_recommender.py"),
    ("evaluation", "10_model_evaluation.py"),
    ("reports", "11_generate_reports.py")
]


def build_parser():
    stage_names = [name for name, _ in PIPELINE]
    parser = argparse.ArgumentParser(
        description=(
            "Run the Yelp restaurant recommendation project from data "
            "preparation through evaluation."
        )
    )
    parser.add_argument(
        "--start-at",
        choices=stage_names,
        default=stage_names[0],
        help="Start at this pipeline stage (default: clean)."
    )
    parser.add_argument(
        "--stop-after",
        choices=stage_names,
        default=stage_names[-1],
        help="Stop after this pipeline stage (default: evaluation)."
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="List the pipeline stages without running them."
    )
    parser.add_argument(
        "--reuse-als-model",
        action="store_true",
        help=(
            "Reuse the saved ALS model when starting at als, instead of "
            "training it again."
        )
    )
    return parser


def run_pipeline(start_at, stop_after, reuse_als_model=False):
    stage_names = [name for name, _ in PIPELINE]
    start_index = stage_names.index(start_at)
    stop_index = stage_names.index(stop_after)
    if start_index > stop_index:
        raise ValueError("--start-at must appear before --stop-after.")
    if reuse_als_model and start_at != "als":
        raise ValueError("--reuse-als-model requires --start-at als.")

    environment = os.environ.copy()
    configured_python = Path(environment.get("PYSPARK_PYTHON", ""))
    if not configured_python.is_file():
        environment["PYSPARK_PYTHON"] = sys.executable

    selected_steps = PIPELINE[start_index:stop_index + 1]
    for stage_name, script_name in selected_steps:
        script_path = SRC_DIR / script_name
        if not script_path.is_file():
            raise FileNotFoundError(f"Pipeline script not found: {script_path}")
        print(f"\n=== Running stage: {stage_name} ===", flush=True)
        command = [sys.executable, str(script_path)]
        if stage_name == "als" and reuse_als_model:
            command.append("--reuse-model")
        subprocess.run(
            command,
            cwd=str(BASE_DIR),
            env=environment,
            check=True
        )
    print("\nPipeline completed successfully.")


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.list_stages:
        for stage_name, script_name in PIPELINE:
            print(f"{stage_name}: src/{script_name}")
        return
    try:
        run_pipeline(
            args.start_at,
            args.stop_after,
            reuse_als_model=args.reuse_als_model
        )
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Pipeline failed: {error}\n")


if __name__ == "__main__":
    main()