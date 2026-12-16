
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, max as spark_max, log1p, greatest, lit

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# STEP 1: Start Spark
spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("FraudLogisticRegression")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# STEP 2: Load the dataset
df = spark.read.csv(
    "data/paysim.csv",
    header=True,
    inferSchema=True
)

# STEP 3: Split by simulated time
last_hour = df.agg(spark_max("step")).first()[0]
split_hour = int(last_hour * 0.8)

train = df.filter(col("step") <= split_hour)
test = df.filter(col("step") > split_hour)

print("Training/testing split hour:", split_hour)

# STEP 4: Handle the rare fraud class
# Keep all training fraud cases and a sample of legitimate cases.
fraud_train = train.filter(col("isFraud") == 1)
legitimate_train = train.filter(col("isFraud") == 0)

sampled_legitimate = legitimate_train.sample(
    withReplacement=False,
    fraction=0.05,
    seed=42
)

train_balanced = fraud_train.unionByName(sampled_legitimate)

# STEP 5: Prepare numeric features
def prepare_features(data):
    return (
        data
        .withColumn("log_amount", log1p(greatest(col("amount"), lit(0.0))))
        .withColumn("log_oldbalanceOrg", log1p(greatest(col("oldbalanceOrg"), lit(0.0))))
        .withColumn("log_oldbalanceDest", log1p(greatest(col("oldbalanceDest"), lit(0.0))))
        .withColumn("label", col("isFraud").cast("double"))
    )

training_data = prepare_features(train_balanced)
testing_data = prepare_features(test)

# STEP 6: Convert transaction type to a numeric feature
indexer = StringIndexer(
    inputCol="type",
    outputCol="type_index",
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=["type_index"],
    outputCols=["type_vector"]
)

assembler = VectorAssembler(
    inputCols=[
        "type_vector",
        "log_amount",
        "log_oldbalanceOrg",
        "log_oldbalanceDest"
    ],
    outputCol="features"
)

# STEP 7: Create the Logistic Regression model
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=30,
    regParam=0.01
)

pipeline = Pipeline(stages=[
    indexer,
    encoder,
    assembler,
    lr
])

# STEP 8: Train
print("\nTraining Logistic Regression model...")
model = pipeline.fit(training_data)

# STEP 9: Predict on unseen test data
predictions = model.transform(testing_data)

print("\n===== PREDICTION RESULTS =====")

# Show how many cases fall in each actual/predicted group
predictions.groupBy("label", "prediction").count().orderBy(
    "label", "prediction"
).show()

# STEP 10: Calculate evaluation metrics
rows = {
    (int(r["label"]), int(r["prediction"])): r["count"]
    for r in predictions.groupBy("label", "prediction").count().collect()
}

tn = rows.get((0, 0), 0)
fp = rows.get((0, 1), 0)
fn = rows.get((1, 0), 0)
tp = rows.get((1, 1), 0)

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

pr_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

pr_auc = pr_evaluator.evaluate(predictions)

print("\n===== MODEL PERFORMANCE =====")
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print("True negatives:", tn)
print("Precision: {:.4f}".format(precision))
print("Recall: {:.4f}".format(recall))
print("F1-score: {:.4f}".format(f1))
print("PR-AUC: {:.4f}".format(pr_auc))

spark.stop()
