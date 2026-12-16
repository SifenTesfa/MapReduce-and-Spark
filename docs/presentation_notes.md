# Speaking notes for the PaySim dashboard

## Executive Overview

“Today I’ll show how I used Hadoop and Spark to study fraud in PaySim. PaySim is a simulation of mobile-money transactions. The dataset has over 6.3 million transactions, but only about 13 in 10,000 are fraud. That’s why a model can look accurate even if it misses every fraud.”

**Point to the workflow.** “Hadoop and Spark each start with the same dataset. We compare their results. Then we use PaySim to train and test models, and we show the results here.”

## Fraud Analytics

“CASH_OUT had slightly more fraud cases, but TRANSFER had the higher fraud rate. About 0.77% of transfers were fraud, compared with 0.18% of cash-outs. The count tells us how many cases there were. The rate tells us how common fraud was within that type.”

**Show the hour filter.** “Our highest count was 40 at simulated hour 212. That hour is a step in the simulation. The amounts here are also simulated, with no specified currency.”

## Hadoop MapReduce vs. Apache Spark

“I used Hadoop and Spark to answer the same four questions. How much fraud was there? Which types had fraud? What amounts were involved? And when did it happen?”

**Point to the hourly code examples.** “With Hadoop, I read the file from HDFS. The mapper sends the hour and a count of one for each fraud. Hadoop brings the same hours together, and the reducer adds their counts. With Spark, I load the CSV as a table, keep the fraud rows, group them by hour, and count each group.”

“Both tools gave the same answers on all four tasks. That agreement helps check our work. We haven’t measured which one is faster.”

## Machine Learning Comparison

“On the final test, both models saw the same transactions from simulated hours 632 to 743. There were 1,252 real fraud cases in that test. Logistic Regression found 290 and raised 187 false alarms. Random Forest found 481 and raised 298 false alarms. The forest caught more fraud, but it also sent more legitimate transactions for review.”

**Point to one confusion matrix.** “The rows tell us what really happened. The columns tell us what the model decided. Recall tells us how much fraud we caught. Precision tells us how often our alerts were right.”

**If asked about the earlier results:** “The earlier test started at hour 595 and had 1,654 frauds. Logistic Regression found 116 with no false alarms. Random Forest found 916 with 50 false alarms. That experiment also used different inputs and cutoffs, so I compare the two models within each test.”

## Live Fraud Prediction

“The model uses three details I can enter here: transaction type, amount, and simulated hour. It gives a score. A score of about 0.4463 or higher flags the transaction for review.”

**Click Load Fraud Example, then Predict Fraud.** “This cash-out scores 0.8983, so the model flags it.” **Repeat with Load Legitimate Example.** “This cash-in scores 0.0183, which is below the cutoff. These are example decisions on simulated data. A score is a model output, not a real-world chance of fraud.”

Run one prediction before class so Spark is ready.

## Project Methodology

“I started with one dataset and checked the same four results using two tools. For the model, I trained on early hours, chose settings on the next group of hours, and tested on the last group. Keeping those periods separate helps show how the model works on later transactions.”

“The data is simulated, fraud is rare, and the model still misses cases and raises false alarms. The dashboard shows what this project can demonstrate and where more testing is needed.”

---

# Presentation notes — Distributed Financial Fraud Analysis and Prediction

## 1. Project introduction

The core assignment uses **Hadoop MapReduce and Apache Spark** to analyze the same PaySim dataset. Spark MLlib adds a fraud classification experiment. The Streamlit dashboard presents the evidence and runs the fitted model for one transaction at a time.

## 2. Financial fraud problem

A fraud alert has a cost when it delays legitimate transactions. A missed fraud has a different cost. With a base rate of 0.1291%, accuracy alone can conceal a model that catches no fraud.

## 3. Project objectives

- Implement four batch analytics exercises with Hadoop Streaming and reproduce them with Spark DataFrames.
- Reconcile the results and explain the differences between the programming models.
- Compare two classifiers with chronological validation and demonstrate a real model decision.

## 4. PaySim dataset

PaySim is a mobile-money simulator. This CSV contains **6,362,620 transactions**, **8,213 frauds**, and **6,354,407 legitimate transactions**. The `step` field represents simulated hours. Amounts are simulated values with unspecified currency. The author warns that fraud cancellation can affect balance fields. [PaySim dataset and author notes](https://www.kaggle.com/ealaxi/paysim1/metadata)

## 5. Hadoop MapReduce architecture

HDFS stores the input and output. YARN schedules tasks on the worker. Hadoop Streaming passes text lines to Python mappers and reducers.

**HDFS input → Mapper → Shuffle and sort → Reducer → HDFS output**

For hourly fraud, the mapper emits `hour → 1` for each fraud. Shuffle and sort group the counts by hour. The reducer adds the values for each hour. [Apache Hadoop MapReduce tutorial](https://hadoop.apache.org/docs/r3.2.1/hadoop-mapreduce-client/hadoop-mapreduce-client-core/MapReduceTutorial.html)

## 6. Hadoop implementation and four exercises

The Hadoop 3.2.1 Docker Compose cluster runs the Python Streaming scripts on the NodeManager. The four mapper/reducer pairs produce:

1. Fraud and legitimate counts.
2. Counts and fraud rates by transaction type.
3. Counts and total fraudulent transaction amounts by type.
4. Fraud counts by simulated hour.

Use the actual hourly mapper and reducer shown on the dashboard to explain their input and output contracts. The project results are saved under `results/`.

## 7. Apache Spark architecture

**CSV → DataFrame → Logical transformations → Execution plan → Results**

Spark builds a plan as DataFrame transformations are defined. Actions such as `show()` execute the plan. Grouped aggregation can move records between partitions. This project's Spark run uses `local[2]` with PySpark 3.5.10 and Java 17.

## 8. Spark implementation and four exercises

`spark/fraud_analysis.py` uses `filter()`, `groupBy()`, `count()`, `sum()`, and `orderBy()` for the four exercises. The dashboard's one-time verification reran all four Spark aggregations and checked counts, amounts, and each hour against the actual Hadoop outputs.

## 9. Hadoop versus Spark comparison

| Topic | Hadoop Streaming | Spark DataFrames |
|---|---|---|
| Programming | Explicit key–value data and two scripts per exercise | Declarative operations in one analysis script |
| Input | CSV in HDFS | CSV read as a DataFrame |
| Execution | YARN task scheduling and explicit map/shuffle/reduce | Spark executes a plan with stages and partitions |
| Recovery | Task retries and configured HDFS replication | Task reruns and recomputation from lineage, with local-mode host limits |
| Results | Four saved outputs | Matched all four in an independent Spark reconciliation |

## 10. Execution performance

**Execution-time benchmark not yet measured.** Equivalent outputs support correctness. A future timing study should identify input placement, versions, resource allocation, job startup boundaries, cache state, and repeated runs. The existing Hadoop Docker and Spark local setups are different execution environments.

## 11. Fraud analytics findings

- **CASH_OUT** accounts for 4,116 frauds out of 2,237,500 transactions (0.1840%).
- **TRANSFER** accounts for 4,097 frauds out of 532,909 transactions (0.7688%). It has the higher rate.
- CASH_IN, PAYMENT, and DEBIT have zero recorded frauds in this dataset.
- Fraudulent simulated amounts total **5,989,202,243.83** for CASH_OUT and **6,067,213,184.01** for TRANSFER. Their means are **1,455,102.59** and **1,480,891.67** respectively.
- Fraud appears in **741** simulated hours. The peak is **40** at hour **212**.

## 12. Logistic Regression

Logistic Regression is a linear baseline in the engineered feature space. The reproduced historical run detected 116 frauds with no false alerts at 0.50. The final balance-free version detected 290 with 187 false alerts at 0.33.

## 13. Random Forest

Random Forest aggregates decisions from multiple trees. The reproduced historical run detected 916 frauds with 50 false alerts. The final 20-tree, depth-9 forest detected 481 with 298 false alerts at 0.31. The live dashboard loads the newer recall-target forest, which caught 871 of 1,304 frauds on its holdout.

## 14. Machine-learning evaluation

Hours 1–520 trained the new classifiers, hours 521–631 selected the settings and cutoffs by validation F1, and hours 632–743 formed the unresampled final test (89,466 transactions and 1,252 frauds). The final models use transaction type, log amount, and cyclic simulated hour.

| Final model | TP | FP | TN | FN | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 290 | 187 | 88,027 | 962 | 60.80% | 23.16% | 0.3355 | 0.3064 |
| Random Forest | 481 | 298 | 87,916 | 771 | 61.75% | 38.42% | 0.4737 | 0.4594 |

The forest's **61.75% precision** means 481 of its 779 alerts were fraud. **38.42% recall** means it found 481 of 1,252 actual frauds. **F1** combines precision and recall. **PR-AUC** summarizes their trade-off over cutoffs. **Accuracy** would already be 98.60% for an always-legitimate rule with zero recall. Compare the two models within the same evaluation view because the legacy and final experiments have different windows and features.

## 15. Interactive fraud prediction demonstration

1. Before class, start the dashboard from the project root, then open the local URL.
2. Show **Executive Overview**, followed by **Hadoop vs. Spark**. Use the workflow diagrams and reconciliation table to explain the assignment.
3. On **Fraud Analytics**, compare CASH_OUT with TRANSFER and narrow the hour filter around 212.
4. Open **Machine Learning Comparison**. Explain one confusion matrix and switch to the reproduced legacy results if discussing the historical 916 versus 116 detected frauds.
5. Open **Live Fraud Prediction**. Click **Load Fraud Example**, then **Predict Fraud**. The real PaySim row (CASH_OUT, 1,672,570.76, hour 401) scores **0.8983** and triggers **Potential Fraud**.
6. Load and predict the legitimate example (CASH_IN, 1,451.49, hour 401). Its score is **0.0183**, which yields **Predicted Legitimate**.
7. Change the type, amount or simulated hour and submit again. Explain that the saved preprocessing and forest calculate every score. The first prediction initializes Spark, so warm it up before presenting.

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
.venv/bin/python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Dependency setup if needed is `.venv/bin/python -m pip install -r dashboard/requirements.txt`.

## 16. Limitations and future work

PaySim is synthetic, fraud prevalence varies across time, balances can reflect simulator behavior, and the model score is uncalibrated. The demo examples were selected because the model classifies them correctly. Future work could measure controlled processing performance, test generalization on an independent dataset, calibrate scores, and incorporate alert-review costs.

## 17. Conclusion

Hadoop and Spark agreed on the four analytical results despite expressing the computations differently. The balance-free Random Forest had the best final F1 and PR-AUC, and the dashboard serves that fitted model for interactive demonstration.

Project evidence is available in [the model experiment report](../results/ml_experiment_report.md), [the dashboard reconciliation snapshot](../dashboard/verified_artifacts.json), and [the final model comparison](../results/ml_experiment/model_comparison.csv).
