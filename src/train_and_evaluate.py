"""
Student Performance Predictor — End-to-End Training & Evaluation Pipeline.

Main Task: Regression (predicting final grade G3, 0-20) with and without G1/G2.
Early-Warning Classification (without G1/G2, Pass: G3 >= 10, Fail: G3 < 10):
- Groups students using the 13 UCI demographic columns (`DEMOGRAPHIC_KEYS_13`).
- Holds out a 20% test set via StratifiedGroupKFold.
- On the 80% training set only, uses 5-fold StratifiedGroupKFold to compare
  balanced Logistic Regression and balanced Random Forest and select the model
  and P(Fail) threshold achieving >= 80% Fail Recall with the fewest false alarms.
- Evaluates the selected model and threshold once on the held-out test set.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DEMOGRAPHIC_KEYS_13 = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]


def ensure_directories() -> None:
    """Create data and outputs directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset_if_needed() -> Tuple[Path, Path]:
    """Ensure `student-mat.csv` and `student-por.csv` exist in `data/`."""
    mat_path = DATA_DIR / "student-mat.csv"
    por_path = DATA_DIR / "student-por.csv"
    if mat_path.exists() and por_path.exists():
        return mat_path, por_path

    with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as resp:
        outer_bytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer_zip:
        names = outer_zip.namelist()
        if "student.zip" in names:
            with zipfile.ZipFile(io.BytesIO(outer_zip.read("student.zip"))) as inner_zip:
                for target_name in ("student-mat.csv", "student-por.csv"):
                    for member in inner_zip.namelist():
                        if member.endswith(target_name):
                            (DATA_DIR / target_name).write_bytes(inner_zip.read(member))
        else:
            for target_name in ("student-mat.csv", "student-por.csv"):
                for member in names:
                    if member.endswith(target_name):
                        (DATA_DIR / target_name).write_bytes(outer_zip.read(member))
    return mat_path, por_path


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Math, Portuguese, and combined datasets with a `subject` indicator."""
    mat_path, por_path = download_dataset_if_needed()
    df_mat = pd.read_csv(mat_path, sep=";")
    df_por = pd.read_csv(por_path, sep=";")
    df_mat_l = df_mat.copy()
    df_mat_l["subject"] = "Math"
    df_por_l = df_por.copy()
    df_por_l["subject"] = "Portuguese"
    df_combined = pd.concat([df_mat_l, df_por_l], ignore_index=True)
    return df_mat, df_por, df_combined


def assign_demographic_groups_13(df_combined: pd.DataFrame) -> pd.Series:
    """Group students using only the 13 UCI demographic columns."""
    return df_combined[DEMOGRAPHIC_KEYS_13].astype(str).agg("|".join, axis=1).rename("demo_group_13")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract feature names from a fitted ColumnTransformer."""
    names: List[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            names.extend(trans.get_feature_names_out(cols).tolist())
    return names


def run_eda(df_mat: pd.DataFrame, df_por: pd.DataFrame, df_combined: pd.DataFrame, groups: pd.Series) -> None:
    """Save EDA charts to `outputs/`."""
    sns.set_theme(style="whitegrid", palette="muted")
    print(f"Dataset: Math={df_mat.shape}, Portuguese={df_por.shape}, Combined={df_combined.shape}, 13-key groups={groups.nunique()}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(data=df_combined, x="G3", hue="subject", bins=21, kde=True, multiple="dodge", ax=axes[0])
    axes[0].axvline(10, color="crimson", linestyle="--", linewidth=1.8, label="Pass Threshold (G3 = 10)")
    axes[0].set_title("Final Grade (G3) Distribution by Subject")
    axes[0].set_xlabel("Final Grade (G3, 0–20)")
    axes[0].legend()

    pass_rate = (df_combined["G3"] >= 10).value_counts().rename({True: "Pass (G3 >= 10)", False: "Fail (G3 < 10)"})
    sns.barplot(x=pass_rate.index, y=pass_rate.values, hue=pass_rate.index, legend=False, ax=axes[1], palette=["#2ecc71", "#e74c3c"])
    for idx, val in enumerate(pass_rate.values):
        axes[1].text(idx, val + 12, f"{val} ({val / len(df_combined) * 100:.1f}%)", ha="center", fontweight="bold")
    axes[1].set_title("Overall Pass vs. Fail Breakdown (78.0% / 22.0%)")
    axes[1].set_ylim(0, max(pass_rate.values) * 1.15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_grade_distribution.png", dpi=150)
    plt.close(fig)

    num_cols = df_combined.select_dtypes(include=[np.number]).columns.tolist()
    corr = df_combined[num_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, annot_kws={"size": 8}, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features", fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.boxplot(data=df_combined, x="studytime", y="G3", hue="studytime", legend=False, palette="Blues", ax=axes[0])
    axes[0].set_title("Weekly Study Time vs. G3")
    sns.boxplot(data=df_combined, x="failures", y="G3", hue="failures", legend=False, palette="Reds_r", ax=axes[1])
    axes[1].set_title("Past Failures vs. G3")
    sns.regplot(data=df_combined, x="absences", y="G3", scatter_kws={"alpha": 0.35, "s": 25}, line_kws={"color": "crimson"}, ax=axes[2])
    axes[2].set_title("Absences vs. G3")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_feature_relationships.png", dpi=150)
    plt.close(fig)


def evaluate_regression_scenario(
    df: pd.DataFrame, groups: pd.Series, include_prior_grades: bool
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Main Task: Regression (G3: 0-20) using GroupShuffleSplit holdout + 5-fold GroupKFold."""
    drop_cols = ["G3"] if include_prior_grades else ["G1", "G2", "G3"]
    X = df.drop(columns=drop_cols)
    y = df["G3"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test, y_train, y_test = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    gkf = GroupKFold(n_splits=5)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    }

    scenario = "With G1 & G2" if include_prior_grades else "Without G1 & G2 (Early Warning)"
    rows, pipes = [], {}
    for name, est in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X)), ("model", est)])
        cv_out = cross_validate(
            pipe, X, y, groups=groups, cv=gkf,
            scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rows.append({
            "Task": "Regression",
            "Scenario": scenario,
            "Model": name,
            "Holdout_MAE": round(float(mean_absolute_error(y_test, preds)), 4),
            "Holdout_RMSE": round(float(root_mean_squared_error(y_test, preds)), 4),
            "Holdout_R2": round(float(r2_score(y_test, preds)), 4),
            "CV_MAE_Mean": round(float((-cv_out["test_neg_mean_absolute_error"]).mean()), 4),
            "CV_MAE_Std": round(float((-cv_out["test_neg_mean_absolute_error"]).std()), 4),
            "CV_RMSE_Mean": round(float((-cv_out["test_neg_root_mean_squared_error"]).mean()), 4),
            "CV_RMSE_Std": round(float((-cv_out["test_neg_root_mean_squared_error"]).std()), 4),
            "CV_R2_Mean": round(float(cv_out["test_r2"].mean()), 4),
            "CV_R2_Std": round(float(cv_out["test_r2"].std()), 4),
        })
        pipes[name] = pipe
    return pd.DataFrame(rows), pipes


def run_early_warning_classification(
    df: pd.DataFrame, groups: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, Pipeline, pd.DataFrame, pd.Series, np.ndarray, float]:
    """Early-warning classification (without G1/G2):
    1. Hold out 20% test set via StratifiedGroupKFold.
    2. On 80% training data only, use 5-fold StratifiedGroupKFold to compare
       balanced Logistic Regression and balanced Random Forest.
    3. Pick the model & P(Fail) threshold achieving >= 80% Fail Recall with
       the fewest false alarms (Pass students flagged as Fail).
    4. Run the selected model & threshold once on the held-out test set.
    """
    X = df.drop(columns=["G1", "G2", "G3"])
    y = (df["G3"] >= 10).astype(int)  # 1 = Pass, 0 = Fail

    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer_sgkf.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }

    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    cv_summary_rows = []
    best_candidates = []

    for model_name, est in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", est)])
        # Out-of-fold probabilities strictly on training data
        oof_proba = cross_val_predict(
            pipe, X_train, y_train, groups=groups_train, cv=inner_sgkf, method="predict_proba"
        )
        p_fail_oof = oof_proba[:, 0]  # Class 0 = Fail

        # Evaluate threshold=0.50 baseline on training OOF
        y_pred_default = np.where(p_fail_oof >= 0.50, 0, 1)
        cv_summary_rows.append({
            "Model": model_name,
            "CV_Default_Balanced_Acc": round(float(balanced_accuracy_score(y_train, y_pred_default)), 4),
            "CV_Default_Macro_F1": round(float(f1_score(y_train, y_pred_default, average="macro")), 4),
            "CV_Default_Fail_Recall": round(float(recall_score(y_train, y_pred_default, pos_label=0)), 4),
        })

        # Search thresholds meeting >= 80% Fail Recall with fewest false alarms on training OOF
        feasible = []
        for t in thresholds:
            y_pred_t = np.where(p_fail_oof >= t, 0, 1)
            fail_rec = recall_score(y_train, y_pred_t, pos_label=0)
            if fail_rec >= 0.80:
                tn, fp, fn, tp = confusion_matrix(y_train, y_pred_t).ravel()
                # Note: with pos_label=0 (Fail), False Alarms = fn (actual Pass predicted as Fail)
                false_alarms = int(fn)
                feasible.append({
                    "Model": model_name,
                    "Threshold_P_Fail": float(t),
                    "Train_CV_Fail_Recall": round(float(fail_rec), 4),
                    "Train_CV_False_Alarms": false_alarms,
                    "Train_CV_Pass_Recall": round(float(recall_score(y_train, y_pred_t, pos_label=1)), 4),
                    "Train_CV_Balanced_Acc": round(float(balanced_accuracy_score(y_train, y_pred_t)), 4),
                })

        feasible_df = pd.DataFrame(feasible).sort_values(
            by=["Train_CV_False_Alarms", "Train_CV_Balanced_Acc"], ascending=[True, False]
        )
        best_for_model = feasible_df.iloc[0].to_dict()
        best_candidates.append(best_for_model)

    cv_df = pd.DataFrame(cv_summary_rows)
    selection_df = pd.DataFrame(best_candidates).sort_values(
        by=["Train_CV_False_Alarms", "Train_CV_Balanced_Acc"], ascending=[True, False]
    )
    winner = selection_df.iloc[0]
    winner_name = str(winner["Model"])
    winner_threshold = float(winner["Threshold_P_Fail"])

    # Fit winning model on full 80% training set and evaluate ONCE on 20% test set
    final_pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", candidates[winner_name])])
    final_pipe.fit(X_train, y_train)
    p_fail_test = final_pipe.predict_proba(X_test)[:, 0]
    y_test_pred = np.where(p_fail_test >= winner_threshold, 0, 1)

    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
    test_results_df = pd.DataFrame([{
        "Model": winner_name,
        "Threshold_P_Fail": winner_threshold,
        "Test_N": len(y_test),
        "Test_Fails": int((y_test == 0).sum()),
        "Test_Passes": int((y_test == 1).sum()),
        "Caught_Fails_TN": int(tn),
        "Missed_Fails_FP": int(fp),
        "False_Alarms_FN": int(fn),
        "Correct_Passes_TP": int(tp),
        "Fail_Recall": round(float(recall_score(y_test, y_test_pred, pos_label=0)), 4),
        "Fail_Precision": round(float(precision_score(y_test, y_test_pred, pos_label=0, zero_division=0)), 4),
        "Pass_Recall": round(float(recall_score(y_test, y_test_pred, pos_label=1)), 4),
        "Pass_Precision": round(float(precision_score(y_test, y_test_pred, pos_label=1, zero_division=0)), 4),
        "Balanced_Accuracy": round(float(balanced_accuracy_score(y_test, y_test_pred)), 4),
        "Macro_F1": round(float(f1_score(y_test, y_test_pred, average="macro")), 4),
        "Accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
    }])

    return selection_df, test_results_df, final_pipe, X_test, y_test, y_test_pred, winner_threshold


def run_early_warning_stability_check(
    df: pd.DataFrame, groups: pd.Series, seeds: List[int] = [42, 100, 202, 303, 404]
) -> pd.DataFrame:
    """Repeat group-aware 80/20 early-warning evaluation across 5 random seeds."""
    X = df.drop(columns=["G1", "G2", "G3"])
    y = (df["G3"] >= 10).astype(int)
    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    seed_rows = []

    for seed in seeds:
        outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        tr_idx, te_idx = next(outer_sgkf.split(X, y, groups=groups))
        X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
        y_train, y_test = y.iloc[tr_idx], y.iloc[te_idx]
        g_train = groups.iloc[tr_idx]

        inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        candidates = {
            "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1),
        }

        best_per_model = []
        for m_name, est in candidates.items():
            pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", est)])
            p_fail_oof = cross_val_predict(
                pipe, X_train, y_train, groups=g_train, cv=inner_sgkf, method="predict_proba"
            )[:, 0]
            feasible = []
            for t in thresholds:
                pred_t = np.where(p_fail_oof >= t, 0, 1)
                f_rec = recall_score(y_train, pred_t, pos_label=0)
                if f_rec >= 0.80:
                    _, _, fn, _ = confusion_matrix(y_train, pred_t).ravel()
                    feasible.append({
                        "Model": m_name,
                        "Threshold_P_Fail": float(t),
                        "Train_CV_False_Alarms": int(fn),
                        "Train_CV_Balanced_Acc": float(balanced_accuracy_score(y_train, pred_t)),
                    })
            best_per_model.append(
                pd.DataFrame(feasible).sort_values(["Train_CV_False_Alarms", "Train_CV_Balanced_Acc"], ascending=[True, False]).iloc[0]
            )

        winner = pd.DataFrame(best_per_model).sort_values(
            ["Train_CV_False_Alarms", "Train_CV_Balanced_Acc"], ascending=[True, False]
        ).iloc[0]
        w_name = str(winner["Model"])
        w_thr = float(winner["Threshold_P_Fail"])

        final_pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", candidates[w_name])])
        final_pipe.fit(X_train, y_train)
        y_pred = np.where(final_pipe.predict_proba(X_test)[:, 0] >= w_thr, 0, 1)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        seed_rows.append({
            "Seed": seed,
            "Selected_Model": w_name,
            "Threshold_P_Fail": w_thr,
            "Fail_Recall": round(float(recall_score(y_test, y_pred, pos_label=0)), 4),
            "False_Alarms": int(fn),
            "Pass_Recall": round(float(recall_score(y_test, y_pred, pos_label=1)), 4),
            "Balanced_Accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
            "Macro_F1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        })

    return pd.DataFrame(seed_rows)


def evaluate_g1_only_cv_comparison(
    df: pd.DataFrame, groups: pd.Series, no_grades_reg_df: pd.DataFrame, no_grades_cv_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare G1-included (G2-excluded) vs. No-G1/G2 using cross-validation only."""
    # 1. Regression: 5-fold GroupKFold with G1 included, G2 excluded (drop G2, G3)
    X_reg = df.drop(columns=["G2", "G3"])
    y_reg = df["G3"]
    gkf = GroupKFold(n_splits=5)
    rf_reg = Pipeline([
        ("preprocessor", build_preprocessor(X_reg)),
        ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    reg_cv = cross_validate(
        rf_reg, X_reg, y_reg, groups=groups, cv=gkf,
        scoring=["neg_mean_absolute_error", "r2"],
    )
    g1_mae_mean = float((-reg_cv["test_neg_mean_absolute_error"]).mean())
    g1_mae_std = float((-reg_cv["test_neg_mean_absolute_error"]).std())
    g1_r2_mean = float(reg_cv["test_r2"].mean())
    g1_r2_std = float(reg_cv["test_r2"].std())

    # 2. Classification: same 80% training split + 5-fold StratifiedGroupKFold + >=80% Fail Recall rule
    X_clf = df.drop(columns=["G2", "G3"])
    y_clf = (df["G3"] >= 10).astype(int)
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, _ = next(outer_sgkf.split(X_clf, y_clf, groups=groups))
    X_train, y_train, g_train = X_clf.iloc[train_idx], y_clf.iloc[train_idx], groups.iloc[train_idx]

    inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }
    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    best_per_model = []
    for m_name, est in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", est)])
        p_fail_oof = cross_val_predict(
            pipe, X_train, y_train, groups=g_train, cv=inner_sgkf, method="predict_proba"
        )[:, 0]
        feasible = []
        for t in thresholds:
            pred_t = np.where(p_fail_oof >= t, 0, 1)
            f_rec = recall_score(y_train, pred_t, pos_label=0)
            if f_rec >= 0.80:
                _, _, fn, _ = confusion_matrix(y_train, pred_t).ravel()
                feasible.append({
                    "Clf_Model": m_name,
                    "Threshold_P_Fail": float(t),
                    "CV_Fail_Recall": round(float(f_rec), 4),
                    "CV_False_Alarms": int(fn),
                    "CV_Balanced_Acc": float(balanced_accuracy_score(y_train, pred_t)),
                })
        best_per_model.append(
            pd.DataFrame(feasible).sort_values(["CV_False_Alarms", "CV_Balanced_Acc"], ascending=[True, False]).iloc[0]
        )
    g1_clf = pd.DataFrame(best_per_model).sort_values(
        ["CV_False_Alarms", "CV_Balanced_Acc"], ascending=[True, False]
    ).iloc[0]

    # Pull existing No-G1/G2 CV metrics without modifying them
    no_reg = no_grades_reg_df[no_grades_reg_df["Model"] == "Random Forest Regressor"].iloc[0]
    no_clf = no_grades_cv_df.iloc[0]

    return pd.DataFrame([
        {
            "Scenario": "Without G1 & G2 (Early Warning)",
            "CV_R2": f"{no_reg['CV_R2_Mean']:.4f} ± {no_reg['CV_R2_Std']:.4f}",
            "CV_MAE": f"{no_reg['CV_MAE_Mean']:.4f} ± {no_reg['CV_MAE_Std']:.4f}",
            "Clf_Model": no_clf["Model"],
            "Threshold_P_Fail": no_clf["Threshold_P_Fail"],
            "CV_Fail_Recall": no_clf["Train_CV_Fail_Recall"],
            "CV_False_Alarms": int(no_clf["Train_CV_False_Alarms"]),
        },
        {
            "Scenario": "With G1 Only (G2 Excluded)",
            "CV_R2": f"{g1_r2_mean:.4f} ± {g1_r2_std:.4f}",
            "CV_MAE": f"{g1_mae_mean:.4f} ± {g1_mae_std:.4f}",
            "Clf_Model": g1_clf["Clf_Model"],
            "Threshold_P_Fail": g1_clf["Threshold_P_Fail"],
            "CV_Fail_Recall": g1_clf["CV_Fail_Recall"],
            "CV_False_Alarms": int(g1_clf["CV_False_Alarms"]),
        },
    ])


def plot_outputs(
    reg_df: pd.DataFrame,
    final_clf_name: str,
    threshold: float,
    y_test: pd.Series,
    y_test_pred: np.ndarray,
    rf_reg_with: Pipeline,
    rf_reg_without: Pipeline,
    clf_pipe: Pipeline,
) -> None:
    """Save regression comparison, final early-warning confusion matrix, and feature importances."""
    # 1. Regression R² Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=reg_df, x="Model", y="CV_R2_Mean", hue="Scenario", ax=ax, palette="viridis")
    ax.set_title("Main Task — Regression (5-Fold GroupKFold): Mean R² Score")
    ax.set_ylabel("Mean R² Score")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "scenario_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Final Early-Warning Confusion Matrix (single test-set run)
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_test_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Fail (0)", "Pass (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Final Test Set — Early Warning\n{final_clf_name} (P(Fail) >= {threshold:.2f})")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 3. Top 10 Feature Importances (Regression With & Without G1/G2)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for title, pipe, ax, pal in [
        ("Regression — With G1 & G2", rf_reg_with, axes[0], "Blues_r"),
        ("Regression — Without G1 & G2", rf_reg_without, axes[1], "Greens_r"),
    ]:
        f_names = get_feature_names(pipe.named_steps["preprocessor"])
        imps = pipe.named_steps["model"].feature_importances_
        imp_df = pd.DataFrame({"Feature": f_names, "Importance": imps}).sort_values("Importance", ascending=False).head(10)
        sns.barplot(data=imp_df, x="Importance", y="Feature", hue="Feature", legend=False, palette=pal, ax=ax)
        ax.set_title(f"Top 10 Features ({title})")
        ax.set_ylabel("")
        for idx, val in enumerate(imp_df["Importance"]):
            ax.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance_top10.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ensure_directories()
    df_mat, df_por, df_combined = load_data()
    groups = assign_demographic_groups_13(df_combined)
    run_eda(df_mat, df_por, df_combined, groups)

    # Main Task: Regression
    reg_with, reg_pipes_with = evaluate_regression_scenario(df_combined, groups, include_prior_grades=True)
    reg_without, reg_pipes_without = evaluate_regression_scenario(df_combined, groups, include_prior_grades=False)
    reg_all = pd.concat([reg_with, reg_without], ignore_index=True)
    reg_all.to_csv(OUTPUT_DIR / "regression_metrics.csv", index=False)

    # Early-Warning Classification (CV on train only -> single test evaluation)
    selection_df, test_df, final_clf_pipe, _, y_test, y_test_pred, threshold = run_early_warning_classification(
        df_combined, groups
    )
    selection_df.to_csv(OUTPUT_DIR / "early_warning_cv_selection.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "classification_metrics.csv", index=False)
    pd.concat([reg_all, test_df], ignore_index=True).to_csv(OUTPUT_DIR / "model_comparison_metrics.csv", index=False)

    stability_df = run_early_warning_stability_check(df_combined, groups)
    stability_df.to_csv(OUTPUT_DIR / "stability_check_5seeds.csv", index=False)

    g1_vs_no_df = evaluate_g1_only_cv_comparison(df_combined, groups, reg_without, selection_df)
    g1_vs_no_df.to_csv(OUTPUT_DIR / "g1_only_vs_no_grades_cv.csv", index=False)

    plot_outputs(
        reg_all,
        str(test_df.iloc[0]["Model"]),
        threshold,
        y_test,
        y_test_pred,
        reg_pipes_with["Random Forest Regressor"],
        reg_pipes_without["Random Forest Regressor"],
        final_clf_pipe,
    )

    print("\n=== Main Task: Regression Results (13-Key Group Holdout + 5-Fold GroupKFold) ===")
    print(reg_all.to_string(index=False))
    print("\n=== Early Warning (Train CV Only, Target >= 80% Fail Recall, Fewest False Alarms) ===")
    print(selection_df.to_string(index=False))
    print("\n=== Early Warning Final Test Set Evaluation (Run Once) ===")
    print(test_df.to_string(index=False))
    print("\n=== Early Warning 5-Seed Stability Check ===")
    print(stability_df.to_string(index=False))
    for col in ["Threshold_P_Fail", "Fail_Recall", "False_Alarms", "Pass_Recall", "Balanced_Accuracy", "Macro_F1"]:
        print(f"  {col:18s}: mean={stability_df[col].mean():.4f} | range=[{stability_df[col].min():.4f}, {stability_df[col].max():.4f}]")
    print("\n=== CV-Only Comparison: With G1 Only (G2 Excluded) vs. Without G1 & G2 ===")
    print(g1_vs_no_df.to_string(index=False))


if __name__ == "__main__":
    main()
