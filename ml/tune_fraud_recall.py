"""Tune the PaySim forest for minimum false alerts at 64% validation recall."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession, functions as F

from evaluate_models import score, score_groups, threshold_metrics, verify_metrics
from train_models import INFERENCE_COLUMNS, SCHEMA, fit, record_counts, sampled, write_csv

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/ml_experiment"
TARGET = 0.64
GRID = (0.50, 0.40, 0.31, 0.25, 0.20, 0.15, 0.10, 0.05)


def minimum_alert_cutoff(groups):
    scores, positive, negative = groups
    caught = positive.cumsum()
    false_alerts = negative.cumsum()
    required = math.ceil(TARGET * int(caught[-1]))
    feasible = np.flatnonzero(caught >= required)
    # Among equal false alert counts, prefer catching more fraud, then the higher cutoff.
    index = min(feasible, key=lambda i: (false_alerts[i], -caught[i], -scores[i]))
    cutoff = float(scores[index])
    return cutoff, threshold_metrics(groups, cutoff)


def run(spark, dataset, baseline, output):
    with dataset.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != (baseline / "dataset_sha256.txt").read_text().strip():
        raise ValueError("Dataset differs from the saved baseline experiment.")
    manifest = json.loads((baseline / "experiment.json").read_text())
    if tuple(manifest["input_columns"]) != INFERENCE_COLUMNS:
        raise ValueError("Unexpected inputs in the saved experiment.")
    data = spark.read.csv(str(dataset), header=True, schema=SCHEMA, mode="FAILFAST").select(
        *INFERENCE_COLUMNS, F.col("isFraud").cast("double").alias("label"))
    splits = manifest["splits"]
    for earlier, later in [("train", "validation"), ("validation", "test")]:
        assert splits[earlier]["last_hour"] < splits[later]["first_hour"]

    def split(name):
        limits = splits[name]
        frame = data.filter(F.col("step").between(limits["first_hour"], limits["last_hour"]))
        assert record_counts(frame, limits["first_hour"], limits["last_hour"]) == limits
        return frame

    validation = split("validation").cache()
    config = manifest["selected"]["rf"]
    original = PipelineModel.load(str(baseline / "pipeline_rf"))
    assert type(original.stages[-1]).__name__ == "RandomForestClassificationModel"
    candidates, sweep, fitted = [], [], {"Original Random Forest": original}

    def validate(name, model, weight):
        groups = score_groups(score(model, validation))
        cutoff, metrics = minimum_alert_cutoff(groups)
        row = dict(model=name, fraud_weight=weight, cutoff=cutoff, **metrics)
        candidates.append(row)
        for value in sorted({*GRID, config["threshold"], cutoff}, reverse=True):
            sweep.append(dict(model=name, fraud_weight=weight, cutoff=value,
                              **threshold_metrics(groups, value)))
        print("Validation choice:", row, flush=True)

    validate("Original Random Forest", original, 1)
    # No false-alert cap was specified. Compare weighting whenever the target
    # requires more false alerts than the deployed cutoff on validation.
    original_best = candidates[0]
    original_default = next(row for row in sweep if row["cutoff"] == config["threshold"])
    if original_best["fp"] > original_default["fp"]:
        training = sampled(split("train"), config["fraction"]).cache()
        for weight in (2, 5, 10):
            name = f"Random Forest, fraud weight {weight}"
            weighted = training.withColumn(
                "training_weight", F.when(F.col("label") == 1, float(weight)).otherwise(1.0))
            model = fit(weighted, "rf", config["features"], config["params"], weighted=True)
            validate(name, model, weight)
            fitted[name] = model
        training.unpersist()
    winner = min(candidates, key=lambda row: (row["fp"], -row["tp"], row["fraud_weight"]))
    output.mkdir(parents=True)
    write_csv(output / "validation_cutoffs.csv", sweep)
    write_csv(output / "validation_candidates.csv", candidates)
    (output / "selection.json").write_text(json.dumps({
        "target_recall": TARGET, "selection": "Fewest validation false alerts at or above target",
        "winner": winner, "splits": splits, "dataset_sha256": digest.hexdigest(),
        "features": list(INFERENCE_COLUMNS), "forest_params": config["params"],
        "legitimate_training_fraction": config["fraction"], "spark": spark.version,
    }, indent=2) + "\n")
    print("Locked selection:", winner, flush=True)
    validation.unpersist()
    if winner["model"] != "Original Random Forest":
        fitted[winner["model"]].save(str(output / "pipeline_rf"))

    # This is the first read of the test split for the new selection.
    test = split("test").cache()
    lr = PipelineModel.load(str(baseline / "pipeline_lr"))
    plans = [
        ("Logistic Regression baseline", lr, manifest["selected"]["lr"]["threshold"]),
        ("Random Forest baseline", original, config["threshold"]),
        ("Selected Random Forest", fitted[winner["model"]], winner["cutoff"]),
    ]
    results = []
    for name, model, cutoff in plans:
        predictions = score(model, test).cache()
        metrics = verify_metrics(predictions, score_groups(predictions), cutoff)
        predictions.unpersist()
        results.append(dict(model=name, cutoff=cutoff, **metrics))
        print("Held-out test:", results[-1], flush=True)
    write_csv(output / "test_comparison.csv", results)
    test.unpersist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/paysim.csv")
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[2]").appName("PaySim recall tuning")
             .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        run(spark, args.data, args.baseline, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
