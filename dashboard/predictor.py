"""Load the experiment's fitted preprocessing and score one transaction."""

import json
import math
import os
import sys
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "results" / "ml_experiment"
LIVE_EXPERIMENT = ROOT / "results" / "rf_fresh_holdout"
INPUTS = ("step", "type", "amount")
SCHEMA = "step int, type string, amount double"


def inference_settings(directory):
    directory = Path(directory)
    if directory == LIVE_EXPERIMENT:
        metadata = json.loads((directory / "selection.json").read_text())
        if metadata["winner"]["features"] != "balance_free":
            raise ValueError("Unexpected features in the live Random Forest.")
        return (float(metadata["winner"]["cutoff"]), metadata["splits"]["train"]["first_hour"],
                metadata["splits"]["test"]["last_hour"])
    metadata = json.loads((directory / "experiment.json").read_text())
    if tuple(metadata["input_columns"]) != INPUTS:
        raise ValueError("Saved pipeline inputs differ from the dashboard form.")
    return (float(metadata["selected"]["rf"]["threshold"]), metadata["splits"]["train"]["first_hour"],
            metadata["splits"]["test"]["last_hour"])


class Predictor:
    def __init__(self, directory=EXPERIMENT):
        from pyspark.ml import PipelineModel
        from pyspark.ml.classification import RandomForestClassificationModel
        from pyspark.ml.feature import StringIndexerModel
        from pyspark.sql import SparkSession

        directory = Path(directory)
        self.threshold, self.first_step, self.last_step = inference_settings(directory)
        if not 0 < self.threshold <= 1:
            raise ValueError("Invalid decision threshold in the saved model settings.")
        model_path = directory / "pipeline_rf"
        if not model_path.is_dir():
            raise FileNotFoundError(f"Missing saved pipeline at {model_path}.")
        if sys.platform == "linux":
            from jdk4py import JAVA_HOME

            os.environ["JAVA_HOME"] = str(JAVA_HOME)
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        self.spark = (SparkSession.builder.master("local[2]").appName("PaySim dashboard")
                      .config("spark.driver.memory", "512m")
                      .config("spark.ui.enabled", "false")
                      .config("spark.ui.showConsoleProgress", "false").getOrCreate())
        self.spark.sparkContext.setLogLevel("ERROR")
        self.model = PipelineModel.load(str(model_path))
        if not isinstance(self.model.stages[-1], RandomForestClassificationModel):
            raise ValueError("Saved pipeline does not end in a fitted Random Forest.")
        indexer = next(s for s in self.model.stages if isinstance(s, StringIndexerModel))
        self.types = tuple(sorted(indexer.labels))
        self.lock = Lock()

    def predict(self, step, transaction_type, amount):
        if not self.first_step <= step <= self.last_step:
            raise ValueError(f"Enter a whole simulated hour from {self.first_step} to {self.last_step}.")
        if transaction_type not in self.types:
            raise ValueError("Select a transaction type supported by the fitted pipeline.")
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Enter a finite transaction amount greater than zero.")
        with self.lock:
            frame = self.spark.createDataFrame([(step, transaction_type, amount)], SCHEMA)
            score = float(self.model.transform(frame).select("probability").first()[0][1])
        return score, score >= self.threshold
