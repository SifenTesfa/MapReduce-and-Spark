"""Evaluation for binary Spark scores at the original class prevalence."""

import math

import numpy as np
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark import SparkContext
from pyspark.sql.column import Column, _to_java_column
from pyspark.sql import functions as F


def vector_to_array(name):
    # Spark 3.5's Python shim imports pandas. Call the same JVM function
    # directly so the local experiment can use the project's existing venv.
    context = SparkContext._active_spark_context
    return Column(context._jvm.org.apache.spark.ml.functions.vector_to_array(
        _to_java_column(name), "float64"
    ))


def score(model, data):
    return model.transform(data).select(
        "label", "prediction", vector_to_array("probability")[1].alias("score"),
        vector_to_array("rawPrediction")[1].alias("raw_score"),
    )


def divide(a, b):
    return a / b if b else 0.0


def confusion(tp, fp, tn, fn):
    return dict(
        total=tp + fp + tn + fn, fraud=tp + fn, tp=tp, fp=fp, tn=tn, fn=fn,
        accuracy=divide(tp + tn, tp + fp + tn + fn),
        precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
        f1=divide(2 * tp, 2 * tp + fp + fn), fraud_detection_rate=divide(tp, tp + fn),
        false_positive_rate=divide(fp, fp + tn),
    )


def score_groups(predictions):
    # Only score/label counts cross to Python. The time windows contain far
    # fewer rows than the source CSV, and no raw transactions are collected.
    groups = predictions.groupBy("score").agg(
        F.sum("label").alias("positive"), F.count("*").alias("total")
    ).orderBy(F.desc("score")).collect()
    scores, positives, totals = np.array(groups, dtype=float).T
    assert np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
    return scores, positives, totals - positives


def threshold_metrics(groups, threshold):
    scores, positives, negatives = groups
    flagged = scores >= threshold
    tp = int(positives[flagged].sum())
    fp = int(negatives[flagged].sum())
    return confusion(tp, fp, int(negatives.sum()) - fp, int(positives.sum()) - tp)


def ranking_and_calibration(groups, odds_factor=1.0):
    scores, positives, negatives = groups
    tp, fp = positives.cumsum(), negatives.cumsum()
    recall, fpr = tp / tp[-1], fp / fp[-1]
    precision = tp / (tp + fp)
    total = tp[-1] + fp[-1]
    adjusted = scores * odds_factor / (1 - scores + scores * odds_factor)
    return dict(
        roc_auc=float(np.trapz(np.r_[0, recall], np.r_[0, fpr])),
        pr_auc=float(np.trapz(np.r_[precision[0], precision], np.r_[0, recall])),
        brier=float((positives @ (1 - scores)**2 + negatives @ scores**2) / total),
        mean_score=float((positives + negatives) @ scores / total),
        base_rate=float(tp[-1] / total),
        prior_adjusted_brier=float(
            (positives @ (1 - adjusted)**2 + negatives @ adjusted**2) / total
        ),
        prior_adjusted_mean=float((positives + negatives) @ adjusted / total),
    )


def spark_auc(predictions, metric, column="score", bins=0):
    return BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol=column, metricName=metric, numBins=bins
    ).evaluate(predictions)


def verify_metrics(predictions, groups, threshold=None):
    predicted_positive = (
        F.col("prediction") == 1 if threshold is None else F.col("score") >= threshold
    )
    counts = {
        (int(r.label), r.flag): r["count"]
        for r in predictions.groupBy("label", predicted_positive.alias("flag")).count().collect()
    }
    metrics = confusion(*(counts.get(key, 0) for key in
                          [(1, True), (0, True), (0, False), (1, False)]))
    # Default Spark class prediction breaks 0.5 ties in favor of class 0.
    cutoff = np.nextafter(0.5, 1.0) if threshold is None else threshold
    assert metrics == threshold_metrics(groups, cutoff)
    ranking = ranking_and_calibration(groups)
    assert metrics["total"] == int(groups[1].sum() + groups[2].sum())
    assert metrics["fraud"] == int(groups[1].sum())
    for name, metric in [("roc_auc", "areaUnderROC"), ("pr_auc", "areaUnderPR")]:
        assert math.isclose(ranking[name], spark_auc(predictions, metric), abs_tol=1e-8)
    return {**metrics, **ranking}
