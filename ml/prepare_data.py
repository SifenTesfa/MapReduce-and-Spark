
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, max as spark_max

spark = (
    SparkSession.builder
    .appName("FraudMLPreparation")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Load PaySim dataset
df = spark.read.csv(
    "data/paysim.csv",
    header=True,
    inferSchema=True
)

# Find the final simulated hour
last_hour = df.agg(spark_max("step")).first()[0]

# Use approximately the first 80% of hours for training
split_hour = int(last_hour * 0.8)

train_df = df.filter(col("step") <= split_hour)
test_df = df.filter(col("step") > split_hour)

print("\n===== MACHINE LEARNING DATA PREPARATION =====")

print("Last simulated hour:", last_hour)
print("Training/testing split hour:", split_hour)

print("\nTRAINING DATA:")
print("Total transactions:", train_df.count())
print("Fraudulent:", train_df.filter(col("isFraud") == 1).count())

print("\nTESTING DATA:")
print("Total transactions:", test_df.count())
print("Fraudulent:", test_df.filter(col("isFraud") == 1).count())

spark.stop()
