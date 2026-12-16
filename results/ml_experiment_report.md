# PaySim fraud prediction with Spark MLlib

## Recommendation

Use the **balance-free Random Forest at a score threshold of 0.31** for the university demonstration. It won on validation F1 and had the highest F1 and PR-AUC on the shared final test. It detected **481 of 1,252 frauds** and falsely flagged **298 of 88,214 legitimate transactions**. The classifier is appropriate for demonstrating chronological evaluation and alert trade-offs on synthetic data. It would need forward validation on independent real data, calibrated scores, and an operational alert review before deployment.

## Why the original results matched

At the start of the audit the two filenames pointed to the opposite classifier families. During the audit the legacy files changed, and the latest copies map `logistic_regression.py` to Logistic Regression and `random_forest.py` to Random Forest. The original scripts and the Spark/Hadoop analysis files were preserved. The legacy audit reads each current pipeline's final estimator and parameters from the source and fits a corresponding pipeline. It checks the fitted classifier type at runtime. I also ran both current legacy scripts with an in-memory print of each final stage type. Both scripts produced the same confusion counts as the audit.

The original split used hours 1–594 for training and 595–743 for testing. The unsampled training set had **6,239,040** rows (6,559 frauds and 6,232,481 legitimate). The 5% legitimate sample retained **317,997** rows (6,559 frauds and 311,438 legitimate). Both models scored the same 123,580 test rows (1,654 frauds and 121,926 legitimate). The chronological predicates are disjoint, and the indexer, encoder and classifier are fitted on sampled training data.

The historical result of 116 true positives, zero false positives and 0.4799 PR-AUC reproduces for **Logistic Regression** using Spark's original binned raw-score evaluator. Random Forest retrained with 30 trees and depth 7 produced 916 true positives and 50 false positives. Their default class predictions differed on **850 of 123,580** paired rows. All paired positive scores differed by more than 10⁻¹², with mean absolute difference 0.01361 and correlation 0.70621. The identical historical entries therefore match one model's result. The files do not preserve enough execution history to establish whether the duplicate was caused by running the wrong script, copied output, or stale output.

The 0.5 cutoff flagged only 116 transactions in the historical Logistic Regression run. This explains its 7.01% recall alongside a ROC-AUC of 0.9525. The old model had some ranking ability, but its default cutoff missed most fraud.

## Split and feature decisions

| Split | Hours | Total | Fraud | Legitimate | Fraud prevalence |
|---|---|---:|---:|---:|---:|
| Train | 1–520 | 6,082,007 | 5,781 | 6,076,226 | 0.095% |
| Validation | 521–631 | 191,147 | 1,180 | 189,967 | 0.617% |
| Final test | 632–743 | 89,466 | 1,252 | 88,214 | 1.399% |

The 70/15/15 proportions apply to simulated hours. Transaction volumes and fraud prevalence vary substantially over time. Validation and final test retain every row in their respective time windows. Historical results already exposed aggregate outcomes for part of the later period. For the new experiment, candidate eligibility, model selection and thresholds were fixed before scoring its final test, and historical reproduction ran after that evaluation.

The saved models use transaction type, log-transformed amount, and a sine/cosine encoding of the simulated hour within a 24-hour cycle. The amount-only ablation keeps type and log amount while dropping the time encoding. The balance diagnostics investigated old balances, amount relative to origin balance, and the full-balance indicator. They reached validation F1 of 0.9966 (Logistic Regression) and 1.0000 (Random Forest). Those results are excluded from final model selection because the PaySim author flags both old and new balances as potentially affected by fraud cancellation. Balance errors calculated with post-transaction fields were excluded. The fitted feature vectors also exclude `isFraud`, `isFlaggedFraud` and account identifiers. The source schema includes these CSV fields so Spark can parse the file, but only the feature allowlist enters a saved classifier. [PaySim dataset author’s note](https://www.kaggle.com/ealaxi/paysim1/metadata)

## Selection and calibration

A lightweight, seeded search tried 2% and 5% legitimate sampling, fivefold fraud weighting, two Logistic Regression regularization levels, two Random Forest depths, and the feature ablations. Every training sample retained all fraud. The winning Logistic Regression used 5% sampling and regularization 0.001. The winning forest used 5% sampling, 20 trees and depth 9. Neither winner used extra positive weights. With the other baseline settings fixed, stronger weighting or lower sampling improved Logistic Regression validation F1 from about 0.255 to 0.279, but reduced Random Forest F1 from 0.428 to about 0.414–0.417. These are conditional comparisons within the small search.

The threshold grid includes 0.5 and explores 0–1 with extra resolution near zero. The rule maximizes validation F1 over eligible configurations and thresholds, breaking ties by fewer false positives and then higher cutoff. On validation, lowering Random Forest's cutoff from 0.50 to 0.31 increased detected fraud from 388 to 536 and false alerts from 437 to 682. Its selected validation F1 was 0.4470. Logistic Regression's selected validation F1 was 0.3136.

Training enrichment and class weights shift the scores away from calibrated fraud probabilities. For example, at the same Logistic Regression regularization, the validation mean score rose from 1.73% at 5% sampling to 3.62% at 2% sampling and 6.00% with fivefold fraud weighting, while validation prevalence stayed at 0.617%. Brier loss rose from 0.00580 to 0.00838 and 0.01514 respectively. A diagnostic prior-odds correction maps effective sampled/weighted training odds back to original training odds. It lowered the weighted model's validation Brier loss but also drove mean scores below validation prevalence, and it worsened both finalists' final-test Brier loss. The prior changes across time and a simple odds adjustment does not establish calibration. The decision rule uses validation-tuned scores as scores.

## Before and after

Historical rows use the legacy test window and legacy balance features. Improved rows use the same final test for both families and the stricter feature set. The difference in windows, base rates and feature eligibility prevents a controlled before-and-after comparison. PR-AUC below is unbinned trapezoidal area; the old binned Logistic Regression PR-AUC was 0.4799. Spark's own unbinned evaluator independently agreed with the NumPy reconstruction. [Spark BinaryClassificationEvaluator](https://spark.apache.org/docs/3.5.10/api/python/reference/api/pyspark.ml.evaluation.BinaryClassificationEvaluator.html)

| Run | Test rows | Actual fraud | Cutoff | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Logistic Regression, reproduced | 123,580 | 1,654 | 0.50 | 116 | 0 | 121,926 | 1,538 | 98.76% | 100.00% | 7.01% | 0.1311 | 0.9525 | 0.4807 | 0.000% |
| Original Random Forest, retrained; historical duplicate invalid for this fit | 123,580 | 1,654 | 0.50 | 916 | 50 | 121,876 | 738 | 99.36% | 94.82% | 55.38% | 0.6992 | 0.9764 | 0.7617 | 0.041% |
| Improved Logistic Regression | 89,466 | 1,252 | 0.33 | 290 | 187 | 88,027 | 962 | 98.72% | 60.80% | 23.16% | 0.3355 | 0.9106 | 0.3064 | 0.212% |
| Improved Random Forest | 89,466 | 1,252 | 0.31 | 481 | 298 | 87,916 | 771 | 98.81% | 61.75% | 38.42% | 0.4737 | 0.9364 | 0.4594 | 0.338% |

Fraud detection rate is recall here. Against the quoted 7.01% recall and zero false positives, the new Logistic Regression recorded +16.15 percentage points and 187 more false positives, and Random Forest recorded +31.41 points and 298 more false positives. Against the reproduced legacy forest, the new forest recorded lower recall and 248 more false positives on its different test window. The clean head-to-head comparison is between the two improved models. The new Random Forest caught 191 more frauds at the cost of 111 more false alerts on the very same transactions.

### Reading the results

- **Confusion matrix** counts correct alerts (TP), false alerts (FP), correctly cleared transactions (TN), and missed frauds (FN). For the selected forest these are 481, 298, 87,916 and 771. They sum to 89,466.
- **Precision** is the fraction of alerts that were fraud. The selected forest's 481 correct alerts out of 779 total alerts gives 61.75%.
- **Recall** is the fraction of actual frauds caught. The forest detected 481 of 1,252, or 38.42%.
- **F1** is the harmonic mean of precision and recall. It is 0.4737 for the selected forest and penalizes a low value of either component.
- **Accuracy** is the fraction of all decisions that were correct. The forest's accuracy was 98.81%. Declaring every transaction legitimate would already give 98.60% accuracy while catching zero frauds.
- **PR-AUC** summarizes the precision–recall trade-off across cutoffs. The forest's area was 0.4594, above the final test fraud prevalence of 0.0140, the horizontal precision reference for an uninformative ranker. **ROC-AUC** summarizes true-positive versus false-positive rates across cutoffs and was 0.9364.

## Reproduction and saved pipelines

Run in the **Mac / VS Code Terminal** from the project root. The output directory must be new.

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -u ml/train_models.py --output "results/ml_run_$(date +%Y%m%d-%H%M%S)"
```

The run uses Spark 3.5.10 in `local[2]` mode, a 4 GB driver heap, eight shuffle partitions, and seed 42. `--mode experiment` runs the improved experiment alone, and `--mode audit` runs the historical audit alone. The dataset SHA-256, sorted time boundaries, fitted model types, validation choices, threshold metrics, final metrics and confusion matrices are in [ml_experiment](ml_experiment/). A second full 12-candidate run produced byte-identical candidate metrics, threshold table, selected configurations, final metrics and confusion matrices. The experiment independently reconciles score-derived and Spark-grouped confusion counts and compares AUC against Spark.

The `pipeline_rf` and `pipeline_lr` directories include the fitted feature transformations, category encoding and classifier. Both were saved and reloaded, and scores matched exactly on 25 unlabeled examples. Supply `step` (integer), `type` (string) and `amount` (double). Apply the saved cutoff explicitly to the positive-class probability because the built-in `prediction` column still uses the classifier's default cutoff.

```python
import json

from pyspark.ml import PipelineModel

run = "results/ml_experiment"
with open(f"{run}/experiment.json") as handle:
    cutoff = json.load(handle)["selected"]["rf"]["threshold"]

pipeline = PipelineModel.load(f"{run}/pipeline_rf")
rows = spark.createDataFrame([(680, "TRANSFER", 5000.0)], "step int, type string, amount double")
for row in pipeline.transform(rows).select("probability").collect():
    score = float(row.probability[1])
    print({"score": score, "alert": score >= cutoff})
```
