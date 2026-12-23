# Student Performance Predictor

An end-to-end Machine Learning project that predicts secondary school student performance using the **UCI Student Performance Dataset (ID: 320)** covering **Mathematics** (`395` students) and **Portuguese** (`649` students), combined into **1,044 student records** with **0 missing values**.

- **Main Task — Regression:** Predict exact final grade `G3` (`0–20`) with and without prior grades (`G1`, `G2`).
- **Early-Warning Classification (without `G1`/`G2`):** Flag at-risk students (`Fail: G3 < 10`, 22.0% of data) using only background, study habits, past failures, and absences.

---

## Project Structure

```text
├── data/
│   ├── student-mat.csv                     # Raw UCI Math dataset (semicolon-delimited)
│   └── student-por.csv                     # Raw UCI Portuguese dataset (semicolon-delimited)
├── notebooks/
│   └── student_performance_analysis.ipynb  # Executed end-to-end walkthrough notebook
├── outputs/
│   ├── eda_grade_distribution.png          # G3 distribution & Pass/Fail class imbalance
│   ├── eda_correlation_heatmap.png         # Numeric feature correlations
│   ├── eda_feature_relationships.png       # studytime, failures, absences vs. G3
│   ├── confusion_matrices.png              # Final early-warning test-set confusion matrix
│   ├── scenario_comparison.png             # Regression 5-fold GroupKFold R² comparison
│   ├── feature_importance_top10.png        # Top 10 regression features (with & without G1/G2)
│   ├── regression_metrics.csv              # Regression holdout + 5-fold GroupKFold metrics
│   ├── early_warning_cv_selection.csv      # Train-only CV threshold selection results
│   ├── classification_metrics.csv          # Final early-warning test-set metrics
│   ├── stability_check_5seeds.csv          # 5-seed early-warning stability check
│   ├── g1_only_vs_no_grades_cv.csv         # CV-only comparison: G1-only vs. No-G1/G2
│   └── model_comparison_metrics.csv        # Combined metrics summary
├── src/
│   └── train_and_evaluate.py               # Modular end-to-end pipeline script
├── requirements.txt                        # Python dependencies
└── README.md                               # Project overview, methodology & results
```

---

## Methodology

1. **13-Column Demographic Grouping:** Records are grouped by the 13 UCI demographic columns (`school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `nursery`, `internet`), yielding **662 groups** so overlapping students across Math and Portuguese stay in the same fold.
2. **Leakage-Free Preprocessing:** `StandardScaler()` and `OneHotEncoder(handle_unknown="ignore")` are wrapped in `ColumnTransformer` inside a `scikit-learn` `Pipeline` so preprocessing fits strictly on training folds.
3. **Main Task (Regression):** Evaluated with `GroupShuffleSplit` (80/20 holdout) and **5-fold `GroupKFold`** (`mean ± std`).
4. **Early-Warning Classification (without `G1`/`G2`):**
   - A 20% test split is held out via `StratifiedGroupKFold`.
   - **On the 80% training set only**, 5-fold `StratifiedGroupKFold` compares **Balanced Logistic Regression** and **Balanced Random Forest** to select the model and `P(Fail)` threshold achieving **>= 80% Fail Recall** with the **fewest false alarms**.
   - The winning model and threshold are then evaluated **once** on the held-out test set.
   - *Methodological Note:* The held-out test split was previously seen during earlier exploratory model comparisons prior to this final train-only threshold-selection protocol.

---

## Results

### Main Task — Regression (`G3`, 0–20)

| Scenario | Model | Holdout MAE | Holdout RMSE | Holdout R² | 5-Fold CV MAE (Mean ± Std) | 5-Fold CV RMSE (Mean ± Std) | 5-Fold CV R² (Mean ± Std) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **With G1 & G2** | Linear Regression | 0.9496 | 1.4726 | 0.8197 | 0.9910 ± 0.0368 | 1.6024 ± 0.0972 | 0.8245 ± 0.0282 |
| **With G1 & G2** | Ridge Regression | 0.9482 | 1.4716 | 0.8200 | 0.9902 ± 0.0365 | 1.6019 ± 0.0970 | 0.8246 ± 0.0282 |
| **With G1 & G2** | Decision Tree Regressor | **0.8180** | **1.3493** | **0.8486** | 0.9600 ± 0.0645 | 1.6905 ± 0.1617 | 0.8029 ± 0.0428 |
| **With G1 & G2** | **Random Forest Regressor** | 0.8581 | 1.4345 | 0.8289 | **0.8949 ± 0.0339** | **1.4560 ± 0.0997** | **0.8554 ± 0.0213** |
| **Without G1 & G2 (Early Warning)** | Linear Regression | 2.4658 | 3.3970 | 0.0407 | 2.5493 ± 0.0712 | 3.5032 ± 0.1397 | 0.1678 ± 0.0630 |
| **Without G1 & G2 (Early Warning)** | Ridge Regression | 2.4649 | 3.3963 | 0.0410 | 2.5479 ± 0.0706 | 3.5015 ± 0.1390 | 0.1686 ± 0.0626 |
| **Without G1 & G2 (Early Warning)** | Decision Tree Regressor | 2.6327 | 3.7197 | -0.1503 | 2.7065 ± 0.0968 | 3.8023 ± 0.1133 | 0.0185 ± 0.0829 |
| **Without G1 & G2 (Early Warning)** | **Random Forest Regressor** | **2.2967** | **3.2709** | **0.1106** | **2.3498 ± 0.0580** | **3.2407 ± 0.0674** | **0.2881 ± 0.0376** |

### Early-Warning Classification — Train-Only CV Selection (>= 80% Fail Recall, Fewest False Alarms)

| Model | Selected `P(Fail)` Threshold | Train CV Fail Recall | Train CV False Alarms | Train CV Pass Recall | Train CV Balanced Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | **0.315** | **0.8098** | **256** | **0.6068** | **0.7083** |
| Logistic Regression (Balanced) | 0.365 | 0.8043 | 269 | 0.5868 | 0.6956 |

### Early-Warning Final Test Set Evaluation (Run Once, `N = 209`: 46 Fails, 163 Passes)

| Model | Threshold | Fail Recall | Fail Precision | Pass Recall | Pass Precision | Balanced Acc | Macro F1 | Caught Fails | False Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | `P(Fail) >= 0.315` | **0.9348** | 0.3981 | 0.6012 | **0.9703** | **0.7680** | 0.6504 | **43 / 46** | 65 |

### Early-Warning 5-Seed Stability Check (`seeds = 42, 100, 202, 303, 404`)

Repeating the full group-aware 80/20 split + train-only CV threshold selection across 5 random seeds (always selecting `Random Forest (Balanced)`):

> **Typical Early-Warning Result:** Across 5 random splits, the model catches **~83% of failing students on average** (`83.5%`, range `73.9%–93.5%`), at the cost of **~61 false alarms on average** (range `54–67` passing students flagged for check-in out of ~163).

| Metric | Mean (5 Seeds) | Min–Max Range |
| :--- | :---: | :---: |
| Selected `P(Fail)` Threshold | 0.3230 | 0.3150 – 0.3300 |
| **Fail Recall** | **0.8348** | 0.7391 – 0.9348 |
| **False Alarms** | **60.8** | 54 – 67 |
| Pass Recall | 0.6270 | 0.5890 – 0.6687 |
| **Balanced Accuracy** | **0.7309** | 0.6933 – 0.7680 |
| Macro F1 | 0.6386 | 0.6160 – 0.6713 |

### Mid-Term (`G1` Only, `G2` Excluded) vs. Early-Warning (`No G1/G2`) — Cross-Validation Only

Comparing both scenarios strictly via 5-fold group-aware cross-validation in `src/train_and_evaluate.py` (not evaluated on the held-out test set; using the same `GroupKFold` regression and `StratifiedGroupKFold` `>= 80%` Fail Recall rule on training data):

| Scenario | CV R² (Mean ± Std) | CV MAE (Mean ± Std) | Selected Classifier | `P(Fail)` Threshold | CV Fail Recall | CV False Alarms |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Without G1 & G2 (Early Warning)** | 0.2881 ± 0.0376 | 2.3498 ± 0.0580 | Random Forest (Balanced) | 0.315 | 0.8098 | 256 |
| **With G1 Only (G2 Excluded)** | **0.7259 ± 0.0224** | **1.3995 ± 0.0677** | Random Forest (Balanced) | 0.470 | **0.8152** | **81** |

---

## Dataset Credit

This project uses the **Student Performance** dataset from the **UCI Machine Learning Repository** (Dataset ID: 320):
- P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance*. In A. Brito and J. Teixeira (Eds.), Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal, April 2008, EUROSIS.
