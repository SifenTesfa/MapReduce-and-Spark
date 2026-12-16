
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# 1. Start Spark
spark = (
    SparkSession.builder
    .appName("FraudDetectionAnalysis")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. Read PaySim CSV dataset
df = spark.read.csv(
    "data/paysim.csv",
    header=True,
    inferSchema=True
)

# 3. Display dataset structure
print("\nDATASET STRUCTURE:")
df.printSchema()

# 4. Count all transactions
total = df.count()

# 5. Count fraudulent transactions
fraud = df.filter(col("isFraud") == 1).count()

# 6. Count legitimate transactions
legitimate = df.filter(col("isFraud") == 0).count()

# 7. Calculate fraud rate
fraud_rate = (fraud / total) * 100

# 8. Display results
print("\n===== SPARK FRAUD ANALYSIS =====")
print("Total transactions:", total)
print("Fraudulent transactions:", fraud)
print("Legitimate transactions:", legitimate)
print("Fraud rate: {:.4f}%".format(fraud_rate))


# Exercise 2: Fraud by transaction type

from pyspark.sql.functions import sum as spark_sum, count, round as spark_round

fraud_by_type = (
    df.groupBy("type")
    .agg(
        count("*").alias("total_transactions"),
        spark_sum("isFraud").alias("fraud_count")
    )
    .withColumn(
        "fraud_rate_percent",
        spark_round(
            (col("fraud_count") / col("total_transactions")) * 100,
            4
        )
    )
    .orderBy(col("fraud_count").desc())
)

print("\n===== SPARK FRAUD BY TRANSACTION TYPE =====")
fraud_by_type.show(truncate=False)


# Exercise 3: Fraudulent transaction amounts by type

from pyspark.sql.functions import sum as spark_sum, count, round as spark_round

fraud_amounts = (
    df.filter(col("isFraud") == 1)
    .groupBy("type")
    .agg(
        count("*").alias("fraud_count"),
        spark_round(spark_sum("amount"), 2).alias("total_fraud_amount"),
        spark_round(
            spark_sum("amount") / count("*"), 2
        ).alias("average_fraud_amount")
    )
    .orderBy(col("fraud_count").desc())
)

print("\n===== SPARK FRAUDULENT AMOUNTS =====")
fraud_amounts.show(truncate=False)


# Exercise 4: Fraud by simulated hour

from pyspark.sql.functions import count

fraud_by_time = (
    df.filter(col("isFraud") == 1)
    .groupBy("step")
    .agg(count("*").alias("fraud_count"))
    .orderBy(col("step").asc())
)

print("\n===== SPARK FRAUD BY TIME =====")

# Number of simulated hours containing fraud
print("Hours containing fraud:", fraud_by_time.count())

# Total fraud cases across all hours
print(
    "Total fraudulent transactions:",
    fraud_by_time.agg(
        spark_sum("fraud_count")
    ).first()[0]
)

# Display 10 hours with the most fraud
print("\nTOP 10 HOURS WITH MOST FRAUD:")

fraud_by_time.orderBy(
    col("fraud_count").desc(),
    col("step").asc()
).show(10, truncate=False)


# 9. Stop Spark
spark.stop()
