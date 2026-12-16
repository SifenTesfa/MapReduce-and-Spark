"""One-time Spark reconciliation and selection of two real demonstration inputs."""

import argparse
from decimal import Decimal
import csv
import json

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from predictor import ROOT, Predictor


def tsv(name):
    with (ROOT / "results" / name).open() as handle:
        return list(csv.reader(handle, delimiter="\t"))


def verify():
    predictor = Predictor()
    try:
        schema = (
            "step INT, type STRING, amount DECIMAL(18,2), nameOrig STRING, oldbalanceOrg DOUBLE, "
            "newbalanceOrig DOUBLE, nameDest STRING, oldbalanceDest DOUBLE, "
            "newbalanceDest DOUBLE, isFraud INT, isFlaggedFraud INT"
        )
        data = predictor.spark.read.csv(str(ROOT / "data/paysim.csv"), header=True,
                                        schema=schema, mode="FAILFAST")
        by_type = {r.type: {"total": r.total, "fraud": r.fraud}
                   for r in data.groupBy("type").agg(
                       F.count("*").alias("total"), F.sum("isFraud").alias("fraud")).collect()}
        fraud = data.filter("isFraud = 1")
        count = sum(item["fraud"] for item in by_type.values())
        legitimate = sum(item["total"] for item in by_type.values()) - count
        amounts = {r.type: {"count": r["count"], "amount": str(r.amount)}
                   for r in fraud.groupBy("type").agg(
                       F.count("*").alias("count"), F.sum("amount").alias("amount")).collect()}
        hours = {r.step: r["count"] for r in fraud.groupBy("step").count().collect()}
        hadoop_counts = dict(tsv("fraud_counts.txt"))
        assert (count, legitimate) == (int(hadoop_counts["Fraud"]), int(hadoop_counts["Legitimate"]))
        for kind, total, fraud_count, rate in tsv("fraud_by_type.tsv"):
            assert by_type[kind] == {"total": int(total), "fraud": int(fraud_count)}
            assert f"{100 * int(fraud_count) / int(total):.4f}" == rate
        assert set(by_type) == {row[0] for row in tsv("fraud_by_type.tsv")}
        assert amounts == {kind: {"count": int(n), "amount": str(Decimal(value))}
                           for kind, n, value in tsv("fraud_amounts.tsv")}
        assert hours == {int(step): int(n) for step, n in tsv("fraud_by_time.tsv")}
        late = data.filter((F.col("step") >= 632) & (F.col("amount") > 0))
        examples = {}
        for label, name in [(1, "fraud"), (0, "legitimate")]:
            sample = late.filter(F.col("isFraud") == label).select(
                "step", "type", F.col("amount").cast("double").alias("amount")).limit(300)
            scored = predictor.model.transform(sample).withColumn("score", vector_to_array("probability")[1])
            matched = scored.filter((F.col("score") >= predictor.threshold) == F.lit(bool(label)))
            row = matched.orderBy("step", "type", "amount").select("step", "type", "amount").first()
            if row is None:
                raise RuntimeError(f"No correctly classified {name} example in the candidate rows.")
            score, alert = predictor.predict(row.step, row.type, row.amount)
            assert alert is bool(label)
            examples[name] = {**row.asDict(), "actual_label": label, "verified_score": score}
        return {
            "spark_version": predictor.spark.version, "dataset": "data/paysim.csv",
            "mode": predictor.spark.sparkContext.master, "threshold": predictor.threshold,
            "counts": {"fraud": count, "legitimate": legitimate},
            "by_type": by_type, "amounts": amounts, "by_hour": dict(sorted(hours.items())),
            "examples": examples,
        }
    finally:
        predictor.spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = verify()
    with open(args.output, "x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result["examples"], indent=2))
    print("All four Spark outputs matched the saved Hadoop outputs.")
