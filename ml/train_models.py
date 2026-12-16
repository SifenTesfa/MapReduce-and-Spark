"""Chronological PaySim experiments with saved Spark preprocessing and classifiers."""

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import platform

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (
    LogisticRegression, LogisticRegressionModel, RandomForestClassifier,
    RandomForestClassificationModel,
)
from pyspark.ml.feature import OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, functions as F

from evaluate_models import (
    ranking_and_calibration, score, score_groups, spark_auc, threshold_metrics, vector_to_array, verify_metrics,
)

SEED = 42
THRESHOLDS = sorted({0.0, 1.0, *(i / 100 for i in range(1, 100)),
                     *(i / 1000 for i in range(1, 10)),
                     *(i / 10000 for i in range(1, 10)),
                     *(i / 100000 for i in range(1, 10))})
MODEL_TYPES = {"lr": LogisticRegressionModel, "rf": RandomForestClassificationModel}
INFERENCE_COLUMNS = ("step", "type", "amount")
RAW_FEATURES = (*INFERENCE_COLUMNS, "oldbalanceOrg", "oldbalanceDest")
SCHEMA = (
    "step INT, type STRING, amount DOUBLE, nameOrig STRING, oldbalanceOrg DOUBLE, "
    "newbalanceOrig DOUBLE, nameDest STRING, oldbalanceDest DOUBLE, "
    "newbalanceDest DOUBLE, isFraud INT, isFlaggedFraud INT"
)
BASE = {
    "log_amount": "log1p(greatest(amount, 0D))",
    "log_oldbalanceOrg": "log1p(greatest(oldbalanceOrg, 0D))",
    "log_oldbalanceDest": "log1p(greatest(oldbalanceDest, 0D))",
}
EXTENDED = {
    "origin_to_amount": "log1p(greatest(oldbalanceOrg, 0D) / greatest(amount, 1D))",
    "amount_to_origin": "log1p(greatest(amount, 0D) / greatest(oldbalanceOrg, 1D))",
    "amount_equals_origin": "IF(amount > 0 AND amount = oldbalanceOrg, 1D, 0D)",
    "zero_origin": "IF(oldbalanceOrg = 0, 1D, 0D)",
    "hour_sin": "sin(2D * pi() * pmod(step - 1, 24) / 24D)",
    "hour_cos": "cos(2D * pi() * pmod(step - 1, 24) / 24D)",
}
MINIMAL = {"log_amount": BASE["log_amount"], "hour_sin": EXTENDED["hour_sin"],
           "hour_cos": EXTENDED["hour_cos"]}
FEATURES = {
    "baseline": BASE,
    "balance_diagnostic": {**BASE, **EXTENDED},
    "balance_free": MINIMAL,
    "amount_only": {"log_amount": BASE["log_amount"]},
    "amount_patterns": {
        **MINIMAL,
        "amount_fraction": "abs(amount - round(amount, 0))",
        "distance_to_100": "abs(amount / 100D - round(amount / 100D, 0))",
        "distance_to_1000": "abs(amount / 1000D - round(amount / 1000D, 0))",
    },
}
ELIGIBLE_FEATURES = {"balance_free", "amount_only"}


def count_labels(data):
    counts = {r.label: r["count"] for r in data.groupBy("label").count().collect()}
    if set(counts) != {0, 1}:
        raise ValueError("Expected both classes and no other labels: {}".format(counts))
    return dict(total=counts[0] + counts[1], fraud=counts[1], legitimate=counts[0])


def sampled(train, fraction):
    return train.filter("label = 1").unionByName(
        train.filter("label = 0").sample(False, fraction, SEED)
    )


def fit(data, family, feature_set, params, weighted=False):
    expressions = FEATURES[feature_set]
    sql = ", ".join("{} AS {}".format(expr, name) for name, expr in expressions.items())
    stages = [
        SQLTransformer(statement="SELECT *, " + sql + " FROM __THIS__"),
        StringIndexer(inputCol="type", outputCol="type_index", handleInvalid="keep"),
        OneHotEncoder(inputCols=["type_index"], outputCols=["type_vector"]),
        VectorAssembler(inputCols=["type_vector", *expressions], outputCol="features"),
    ]
    options = {**params, **({"weightCol": "training_weight"} if weighted else {})}
    estimator = (
        LogisticRegression(**{"maxIter": 30, **options}) if family == "lr"
        else RandomForestClassifier(**{"seed": SEED, **options})
    )
    pipeline = Pipeline(stages=[*stages, estimator]).fit(data)
    assert type(pipeline.stages[-1]) is MODEL_TYPES[family]
    return pipeline


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def record_counts(data, first, last):
    return {"first_hour": first, "last_hour": last, **count_labels(data)}


def config(name, family, features="balance_free", fraction=0.05, weight=1.0, **params):
    return dict(name=name, family=family, features=features, fraction=fraction,
                fraud_weight=weight, params=params)


CONFIGURATIONS = [
    config("lr_balance_diagnostic", "lr", "balance_diagnostic", regParam=0.01),
    config("lr_amount_only", "lr", "amount_only", regParam=0.01),
    config("lr_05", "lr", regParam=0.01),
    config("lr_02", "lr", fraction=0.02, regParam=0.01),
    config("lr_weighted", "lr", weight=5.0, regParam=0.01),
    config("lr_low_reg", "lr", regParam=0.001),
    config("rf_balance_diagnostic", "rf", "balance_diagnostic", numTrees=20, maxDepth=6),
    config("rf_amount_only", "rf", "amount_only", numTrees=20, maxDepth=6),
    config("rf_05", "rf", numTrees=20, maxDepth=6),
    config("rf_02", "rf", fraction=0.02, numTrees=20, maxDepth=6),
    config("rf_weighted", "rf", weight=5.0, numTrees=20, maxDepth=6),
    config("rf_deep", "rf", numTrees=20, maxDepth=9),
]


def model_key(metrics):
    # Prefer fewer false alerts when F1 ties, then the higher cutoff.
    return metrics["f1"], -metrics["fp"], metrics["threshold"]


def run_experiment(data, start, end, out):
    train_end = start - 1 + int((end - start + 1) * 0.70)
    validation_end = start - 1 + int((end - start + 1) * 0.85)
    train = data.filter(F.col("step") <= train_end)
    validation = data.filter(F.col("step").between(train_end + 1, validation_end)).cache()
    split_counts = {
        "train": record_counts(train, start, train_end),
        "validation": record_counts(validation, train_end + 1, validation_end),
    }
    print("Training and validation counts:", split_counts, flush=True)
    samples = {fraction: sampled(train, fraction).cache() for fraction in (0.05, 0.02)}
    sample_counts = {fraction: count_labels(frame) for fraction, frame in samples.items()}
    train_counts = split_counts["train"]
    original_odds = train_counts["fraud"] / train_counts["legitimate"]
    candidates, thresholds, winners = [], [], {}
    for candidate in CONFIGURATIONS:
        print("Fitting", candidate["name"], flush=True)
        family, fraction, weight = (candidate[k] for k in ("family", "fraction", "fraud_weight"))
        training = samples[fraction]
        if weight != 1.0:
            training = training.withColumn(
                "training_weight", F.when(F.col("label") == 1, weight).otherwise(1.0)
            )
        model = fit(training, family, candidate["features"], candidate["params"], weight != 1)
        groups = score_groups(score(model, validation))
        curve = [dict(candidate=candidate["name"], threshold=t,
                      **threshold_metrics(groups, t)) for t in THRESHOLDS]
        thresholds.extend(curve)
        best = max(curve, key=model_key)
        counts = sample_counts[fraction]
        factor = original_odds / (weight * counts["fraud"] / counts["legitimate"])
        eligible = candidate["features"] in ELIGIBLE_FEATURES
        summary = {**candidate, "eligible": eligible, "classifier": type(model.stages[-1]).__name__,
                   "training_total": counts["total"], "training_fraud": counts["fraud"],
                   "training_legitimate": counts["legitimate"], "odds_factor": factor,
                   **best, **ranking_and_calibration(groups, factor)}
        candidates.append(summary)
        if eligible and (family not in winners or model_key(summary) > model_key(winners[family][0])):
            winners[family] = (summary, model)
    picked = max((s for s, _ in winners.values()), key=model_key)["name"]
    write_csv(out / "validation_models.csv", candidates)
    write_csv(out / "threshold_comparison.csv", thresholds)
    manifest = {"seed": SEED, "selection": "maximize validation F1, then fewer FP, then higher threshold",
                "recommended": picked, "selected": {k: v[0] for k, v in winners.items()},
                "feature_choices": FEATURES, "input_columns": INFERENCE_COLUMNS,
                "spark_version": data.sparkSession.version, "python_version": platform.python_version(),
                "spark_master": data.sparkSession.sparkContext.master,
                "spark_shuffle_partitions": data.sparkSession.conf.get("spark.sql.shuffle.partitions"),
                "spark_input_partitions": data.rdd.getNumPartitions(),
                "splits": split_counts}
    # Persist each locked validation choice before querying final test labels.
    (out / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Locked validation choices:", {k: (v[0]["name"], v[0]["threshold"])
          for k, v in winners.items()}, flush=True)
    for frame in samples.values():
        frame.unpersist()
    validation.unpersist()

    test = data.filter(F.col("step") > validation_end).cache()
    split_counts["test"] = record_counts(test, validation_end + 1, end)
    results = []
    for family, (summary, model) in winners.items():
        path = str(out / ("pipeline_" + family))
        model.save(path)
        loaded = PipelineModel.load(path)
        assert type(loaded.stages[-1]) is MODEL_TYPES[family]
        # Inference accepts only raw pre-transaction features, without the label.
        examples = test.select(*INFERENCE_COLUMNS).limit(25).cache()
        scores_before = model.transform(examples).select("probability").collect()
        scores_after = loaded.transform(examples).select("probability").collect()
        assert sorted(tuple(r.probability) for r in scores_before) == sorted(
            tuple(r.probability) for r in scores_after
        ) and len(scores_after) == 25
        examples.unpersist()
        predictions = score(loaded, test.select(*INFERENCE_COLUMNS, "label")).cache()
        groups = score_groups(predictions)
        result = verify_metrics(predictions, groups, summary["threshold"])
        result.update(ranking_and_calibration(groups, summary["odds_factor"]))
        assert result["total"] == split_counts["test"]["total"]
        assert result["fraud"] == split_counts["test"]["fraud"]
        results.append(dict(family=family, candidate=summary["name"],
                            classifier=summary["classifier"], threshold=summary["threshold"], **result))
        predictions.unpersist()
        print("Final test:", results[-1], flush=True)
    write_csv(out / "model_comparison.csv", results)
    write_csv(out / "confusion_matrices.csv", [{k: r[k] for k in
              ("family", "candidate", "threshold", "total", "fraud", "tp", "fp", "tn", "fn")}
              for r in results])
    (out / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    test.unpersist()


def legacy_classifiers():
    """Read the estimator actually passed as the last stage in each legacy file."""
    families = {"LogisticRegression": "lr", "RandomForestClassifier": "rf"}
    for filename in ("logistic_regression.py", "random_forest.py"):
        path = Path(__file__).with_name(filename)
        source = path.read_bytes()
        assignments = {
            node.targets[0].id: node.value for node in ast.parse(source).body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        }
        pipeline = assignments["pipeline"]
        stages = next(arg.value for arg in pipeline.keywords if arg.arg == "stages")
        classifier = assignments[stages.elts[-1].id]
        family = families[classifier.func.id]
        params = {
            kw.arg: ast.literal_eval(kw.value) for kw in classifier.keywords
            if kw.arg not in ("featuresCol", "labelCol")
        }
        yield family, params, filename, hashlib.sha256(source).hexdigest()


def run_audit(data, start, end, out):
    split = int(end * 0.8)
    train, test = data.filter(F.col("step") <= split), data.filter(F.col("step") > split).cache()
    counts = {"train": record_counts(train, start, split),
              "test": record_counts(test, split + 1, end)}
    training = sampled(train, 0.05).cache()
    counts["sampled_train"] = count_labels(training)
    results = []
    scored = test
    legacy = list(legacy_classifiers())
    if {entry[0] for entry in legacy} != {"lr", "rf"}:
        raise ValueError("Legacy audit requires one classifier of each family: {}".format(legacy))
    for family, params, script, digest in legacy:
        print("Auditing", script, flush=True)
        model = fit(training, family, "baseline", params)
        predictions = score(model, test).cache()
        result = verify_metrics(predictions, score_groups(predictions))
        result["original_style_pr_auc"] = spark_auc(predictions, "areaUnderPR", "raw_score", 1000)
        results.append(dict(family=family, original_script=script,
                            source_sha256=digest, classifier=type(model.stages[-1]).__name__, **result))
        predictions.unpersist()
        scored = model.transform(scored).select(
            *scored.columns, F.col("probability").alias(family + "_probability"),
            F.col("prediction").alias(family + "_prediction"),
        )
    lr = vector_to_array("lr_probability")[1]
    rf = vector_to_array("rf_probability")[1]
    comparison = scored.agg(
        F.count("*").alias("paired_rows"),
        F.sum((F.col("lr_prediction") != F.col("rf_prediction")).cast("long")).alias("different_labels"),
        F.sum((F.abs(lr - rf) > 1e-12).cast("long")).alias("different_scores"),
        F.avg(F.abs(lr - rf)).alias("mean_absolute_score_difference"),
        F.corr(lr, rf).alias("score_correlation"),
    ).first().asDict()
    write_csv(out / "original_models_audit.csv", results)
    (out / "original_audit.json").write_text(json.dumps(
        {"split_counts": counts, "paired_scores": comparison}, indent=2) + "\n")
    print("Original audit:", results, counts, comparison, flush=True)
    training.unpersist()
    test.unpersist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/paysim.csv"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--mode", choices=["experiment", "audit", "both"], default="both")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.appName("PaySim fraud experiment").master("local[2]")
             .config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        with args.data.open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        (args.output / "dataset_sha256.txt").write_text(digest.hexdigest() + "\n")
        raw = spark.read.csv(str(args.data), header=True, schema=SCHEMA, mode="FAILFAST")
        data = raw.select(*RAW_FEATURES, F.col("isFraud").cast("double").alias("label"))
        start, end = data.agg(F.min("step"), F.max("step")).first()
        if args.mode in ("experiment", "both"):
            run_experiment(data, start, end, args.output)
        if args.mode in ("audit", "both"):
            run_audit(data, start, end, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
