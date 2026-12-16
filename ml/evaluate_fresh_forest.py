"""Refit the current forest and compare higher-recall variants on new time blocks."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from pyspark.sql import SparkSession, functions as F

from evaluate_models import score, score_groups, threshold_metrics, verify_metrics
from train_models import INFERENCE_COLUMNS, SCHEMA, fit, record_counts, sampled, write_csv
from tune_fraud_recall import GRID, ROOT, TARGET, minimum_alert_cutoff

# Set before reading outcomes. All splits finish before the old validation period.
WINDOWS = {"train": (1, 300), "validation": (301, 400), "test": (401, 520)}
BASELINE = ROOT / "results/rf_recall_64/selection.json"
CANDIDATES = (
    ("Current forest (refit)", "balance_free", 10, 20, 9),
    ("Same forest, weight 1", "balance_free", 1, 20, 9),
    ("Same forest, weight 5", "balance_free", 5, 20, 9),
    ("Same forest, weight 20", "balance_free", 20, 20, 9),
    ("Amount patterns, weight 1", "amount_patterns", 1, 30, 11),
    ("Amount patterns, weight 5", "amount_patterns", 5, 30, 11),
    ("Amount patterns, weight 10", "amount_patterns", 10, 30, 11),
    ("Amount patterns, weight 20", "amount_patterns", 20, 30, 11),
)


def budget_cutoff(groups, budget):
    scores, positives, negatives = groups
    tp, fp = positives.cumsum(), negatives.cumsum()
    eligible = np.flatnonzero(fp <= budget)
    if not len(eligible):
        return float(np.nextafter(1.0, 2.0))
    index = min(eligible, key=lambda i: (-tp[i], fp[i], -scores[i]))
    return float(scores[index])


def run(spark, path, output):
    previous = json.loads(BASELINE.read_text())
    prior_cutoff = previous["winner"]["cutoff"]
    fraction = previous["legitimate_training_fraction"]
    data = spark.read.csv(str(path), header=True, schema=SCHEMA, mode="FAILFAST").select(
        *INFERENCE_COLUMNS, F.col("isFraud").cast("double").alias("label"))

    def window(name):
        return data.filter(F.col("step").between(*WINDOWS[name]))

    train, validation = window("train"), window("validation").cache()
    counts = {name: record_counts(frame, *WINDOWS[name])
              for name, frame in (("train", train), ("validation", validation))}
    training = sampled(train, fraction).cache()
    counts["sampled_train"] = record_counts(training, *WINDOWS["train"])
    candidates, sweep, models = [], [], {}
    for index, (name, features, weight, trees, depth) in enumerate(CANDIDATES):
        frame = training.withColumn(
            "training_weight", F.when(F.col("label") == 1, float(weight)).otherwise(1.0))
        params = {"numTrees": trees, "maxDepth": depth}
        model = fit(frame, "rf", features, params, weighted=weight != 1)
        models[name] = model
        groups = score_groups(score(model, validation))
        cutoff, metrics = minimum_alert_cutoff(groups)
        if index == 0:
            current = threshold_metrics(groups, prior_cutoff)
            budget = current["fp"]
        at_budget = budget_cutoff(groups, budget)
        settings = dict(model=name, features=features, weight=weight, **params)
        row = dict(**settings, cutoff=cutoff, **metrics)
        candidates.append(row)
        for policy, value in [("Recall target", cutoff), ("Same false-alert limit", at_budget),
                              *[("Cutoff sweep", value) for value in sorted({*GRID, prior_cutoff}, reverse=True)]]:
            sweep.append(dict(**settings, policy=policy, cutoff=value, **threshold_metrics(groups, value)))
        print(name, "target", round(metrics["recall"], 4), "FP", metrics["fp"],
              "at budget", threshold_metrics(groups, at_budget)["tp"], flush=True)

    winner = min(candidates, key=lambda row: (row["fp"], -row["tp"]))
    baseline_name = CANDIDATES[0][0]
    matched = {row["model"]: row for row in sweep if row["policy"] == "Same false-alert limit"}
    # The lowest-cost route to 64% can be the baseline itself. Independently
    # choose the strongest different forest at the fixed validation limit.
    budget_alternative = min((row for name, row in matched.items() if name != baseline_name),
                             key=lambda row: (-row["tp"], row["fp"]))
    plans = [
        ("Current cutoff", baseline_name, prior_cutoff),
        ("Recall target", winner["model"], winner["cutoff"]),
        ("Same false-alert limit", baseline_name, matched[baseline_name]["cutoff"]),
        ("Same false-alert limit", budget_alternative["model"], budget_alternative["cutoff"]),
    ]
    output.mkdir(parents=True)
    write_csv(output / "validation_cutoffs.csv", sweep)
    write_csv(output / "validation_candidates.csv", candidates)
    selection = dict(target_recall=TARGET, validation_false_alert_limit=budget, winner=winner,
                     budget_alternative=budget_alternative,
                     protocol="Chronological refit on PaySim hours 1–300; test hours 401–520 were excluded from this run's model and cutoff selection.",
                     splits=counts, plans=plans)
    manifest = output / "selection.json"
    manifest.write_text(json.dumps(selection, indent=2) + "\n")
    print("Locked:", plans, flush=True)
    models[winner["model"]].save(str(output / "pipeline_rf"))
    if budget_alternative["model"] != winner["model"]:
        models[budget_alternative["model"]].save(str(output / "pipeline_rf_budget"))
    training.unpersist()
    validation.unpersist()

    test = window("test").cache()
    counts["test"] = record_counts(test, *WINDOWS["test"])
    rows = []
    for name in dict.fromkeys(name for _, name, _ in plans):
        predictions = score(models[name], test).cache()
        groups = score_groups(predictions)
        for policy, selected, cutoff in plans:
            if selected == name:
                metrics = verify_metrics(predictions, groups, cutoff)
                assert metrics["total"] == counts["test"]["total"]
                rows.append(dict(policy=policy, model=name, cutoff=cutoff, **metrics))
        predictions.unpersist()
    manifest.write_text(json.dumps(selection, indent=2) + "\n")
    write_csv(output / "test_comparison.csv", rows)
    print("Held-out results:", rows, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/paysim.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[2]").appName("PaySim fresh forest evaluation")
             .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        run(spark, args.data, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
