"""
v5 Appendix B addendum: out-of-sample test of the fitted Q1 classifier.

Purpose
-------
Defuse the post-hoc quintile-labelling critique of Appendix B by demonstrating
predictive content beyond the training sample. The v3 classifier fits a pooled
P3 + P4 logistic regression on the full deep-history sample, which is open to
the objection that ranks are determined from the same cohorts that supply the
inception macro features (correlation by construction). This script re-fits
the same specification under temporal splits and reports out-of-sample
performance.

Splits
------
Primary:    pre-1972 train,  1972-1995 test
Sensitivity:pre-1938 train,  1938-1995 test (chronological midpoint of the
            1881-1995 fitted-sample window; balanced halves)
Robustness: stratified 5-fold cross-validation on Q1 membership

Metrics per split
-----------------
- Sample sizes and Q1 base rates on train and test
- Fitted coefficients on the train half vs full-sample reference
- In-sample McFadden pseudo R-squared
- Out-of-sample McFadden pseudo R-squared (test log-likelihood vs
  test-base-rate null log-likelihood)
- Accuracy, TPR, TNR at p=0.5 on train and test

Run from Thesis_Analysis/ directory:
    cd Thesis_Analysis && python3 scripts/v5_appendix_b_oos_test.py
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


# ---------------------------------------------------------------------------
# Paths (resolve relative to repository root so the script is portable)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent           # .../Thesis_Analysis/scripts
ANALYSIS_DIR = SCRIPT_DIR.parent                       # .../Thesis_Analysis
REPO_ROOT = ANALYSIS_DIR.parent                        # .../Thesis copy

DATA_DIR = ANALYSIS_DIR / "Data" / "derived"
RESULTS_DIR = ANALYSIS_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

P3_PATH = DATA_DIR / "p3_30yr_quintiles.csv"
P4_PATH = DATA_DIR / "p4_30yr_quintiles.csv"
MACRO_PATH = DATA_DIR / "macro_context.csv"

RESULTS_TABLE_PATH = RESULTS_DIR / "v5_appendix_b_oos_results.csv"
RESULTS_JSON_PATH = RESULTS_DIR / "v5_appendix_b_oos_results.json"

# Deep-history inception window per v3 script
DEEP_HISTORY_MIN = 1872
DEEP_HISTORY_MAX = 1995

# Splits
PRIMARY_CUT = 1972
SENSITIVITY_CUT = 1938
RANDOM_SEED = 20260512


# ---------------------------------------------------------------------------
# Data loading and pooling (mirror v3 logic exactly)
# ---------------------------------------------------------------------------
def load_pooled_sample() -> pd.DataFrame:
    p3 = pd.read_csv(P3_PATH).assign(portfolio="P3")
    p3["q1_member"] = p3["quintile"] == 1
    p4 = pd.read_csv(P4_PATH).assign(portfolio="P4")
    p4["q1_member"] = p4["quintile"] == 1

    macro = pd.read_csv(MACRO_PATH)
    macro_slice = macro[["year", "us_cape", "us_real_10y_yield"]].copy()
    # Convert real yield from decimal to percentage points to match v3
    macro_slice["us_real_10y_yield"] = macro_slice["us_real_10y_yield"] * 100.0
    macro_slice = macro_slice.rename(
        columns={
            "year": "start_year",
            "us_cape": "inception_us_cape",
            "us_real_10y_yield": "inception_us_real_10y",
        }
    )

    keep_cols = ["start_year", "portfolio", "q1_member"]
    pooled = pd.concat([p3[keep_cols], p4[keep_cols]], ignore_index=True)
    pooled = pooled.merge(macro_slice, on="start_year", how="left")

    mask_window = (pooled["start_year"] >= DEEP_HISTORY_MIN) & (
        pooled["start_year"] <= DEEP_HISTORY_MAX
    )
    mask_complete = (
        pooled["inception_us_cape"].notna()
        & pooled["inception_us_real_10y"].notna()
    )
    sample = pooled[mask_window & mask_complete].copy().reset_index(drop=True)
    return sample


# ---------------------------------------------------------------------------
# Fit and evaluation helpers
# ---------------------------------------------------------------------------
def fit_logit(frame: pd.DataFrame) -> sm.discrete.discrete_model.LogitResults:
    y = frame["q1_member"].astype(int).to_numpy()
    X = frame[["inception_us_cape", "inception_us_real_10y"]].to_numpy()
    X_const = sm.add_constant(X, has_constant="add")
    model = sm.Logit(y, X_const)
    return model.fit(disp=False, maxiter=200)


def predict_prob(params: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    X = frame[["inception_us_cape", "inception_us_real_10y"]].to_numpy()
    X_const = sm.add_constant(X, has_constant="add")
    z = X_const @ params
    # numerically stable logistic
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )


def log_likelihood(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p_safe = np.clip(p, eps, 1 - eps)
    return float(np.sum(y * np.log(p_safe) + (1 - y) * np.log(1 - p_safe)))


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    yhat = (p >= threshold).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    pos = tp + fn
    neg = tn + fp
    tpr = tp / pos if pos > 0 else float("nan")
    tnr = tn / neg if neg > 0 else float("nan")
    accuracy = (tp + tn) / len(y) if len(y) > 0 else float("nan")
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "tpr": tpr, "tnr": tnr, "accuracy": accuracy,
        "n": int(len(y)), "n_pos": int(pos), "n_neg": int(neg),
    }


def pseudo_r2_oos(y_test: np.ndarray, p_test: np.ndarray) -> float:
    """McFadden pseudo R^2 on the held-out sample.

    LL_full uses the trained model's predictions on the test set.
    LL_null uses the test-set base rate as the constant prediction.
    Can be negative if the model predicts worse than the test base rate.
    """
    if len(y_test) == 0:
        return float("nan")
    p_null = float(y_test.mean())
    if p_null in (0.0, 1.0):
        return float("nan")
    ll_full = log_likelihood(y_test, p_test)
    ll_null = log_likelihood(y_test, np.full_like(y_test, p_null, dtype=float))
    return 1.0 - (ll_full / ll_null)


# ---------------------------------------------------------------------------
# Main routines
# ---------------------------------------------------------------------------
def temporal_split_report(
    sample: pd.DataFrame, cut_year: int, label: str
) -> dict:
    """Fit on cohorts with start_year < cut_year, evaluate on >= cut_year."""
    train = sample[sample["start_year"] < cut_year].copy()
    test = sample[sample["start_year"] >= cut_year].copy()

    fit = fit_logit(train)
    params = fit.params

    # Train (in-sample) metrics
    y_tr = train["q1_member"].astype(int).to_numpy()
    p_tr = predict_prob(params, train)
    is_metrics = classification_metrics(y_tr, p_tr)
    is_pr2 = 1 - (fit.llf / fit.llnull) if fit.llnull < 0 else float("nan")
    is_auc = (
        roc_auc_score(y_tr, p_tr)
        if (y_tr.min() == 0 and y_tr.max() == 1)
        else float("nan")
    )

    # Test (out-of-sample) metrics
    y_te = test["q1_member"].astype(int).to_numpy()
    p_te = predict_prob(params, test)
    oos_metrics = classification_metrics(y_te, p_te)
    oos_pr2 = pseudo_r2_oos(y_te, p_te)
    oos_auc = (
        roc_auc_score(y_te, p_te)
        if (y_te.min() == 0 and y_te.max() == 1)
        else float("nan")
    )

    return {
        "label": label,
        "cut_year": cut_year,
        "n_train": len(train),
        "n_test": len(test),
        "train_q1_share": float(y_tr.mean()),
        "test_q1_share": float(y_te.mean()),
        "coef_intercept": float(params[0]),
        "coef_cape": float(params[1]),
        "coef_real_yield": float(params[2]),
        "se_intercept": float(fit.bse[0]),
        "se_cape": float(fit.bse[1]),
        "se_real_yield": float(fit.bse[2]),
        "z_cape": float(params[1] / fit.bse[1]),
        "z_real_yield": float(params[2] / fit.bse[2]),
        "is_pseudo_r2": float(is_pr2),
        "oos_pseudo_r2": float(oos_pr2),
        "is_auc": float(is_auc),
        "oos_auc": float(oos_auc),
        "is_accuracy": is_metrics["accuracy"],
        "is_tpr": is_metrics["tpr"],
        "is_tnr": is_metrics["tnr"],
        "oos_accuracy": oos_metrics["accuracy"],
        "oos_tpr": oos_metrics["tpr"],
        "oos_tnr": oos_metrics["tnr"],
        "is_confusion": {k: is_metrics[k] for k in ("tp", "tn", "fp", "fn")},
        "oos_confusion": {k: oos_metrics[k] for k in ("tp", "tn", "fp", "fn")},
    }


def kfold_report(sample: pd.DataFrame, n_splits: int = 5) -> dict:
    """Stratified k-fold CV on Q1 membership."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    y_all = sample["q1_member"].astype(int).to_numpy()

    fold_records = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(sample, y_all), start=1):
        train = sample.iloc[train_idx].copy()
        test = sample.iloc[test_idx].copy()

        fit = fit_logit(train)
        params = fit.params

        y_te = test["q1_member"].astype(int).to_numpy()
        p_te = predict_prob(params, test)
        oos_metrics = classification_metrics(y_te, p_te)
        oos_pr2 = pseudo_r2_oos(y_te, p_te)
        oos_auc = (
            roc_auc_score(y_te, p_te)
            if (y_te.min() == 0 and y_te.max() == 1)
            else float("nan")
        )

        fold_records.append({
            "fold": fold_idx,
            "n_train": len(train),
            "n_test": len(test),
            "test_q1_share": float(y_te.mean()),
            "coef_cape": float(params[1]),
            "coef_real_yield": float(params[2]),
            "oos_pseudo_r2": float(oos_pr2),
            "oos_auc": float(oos_auc),
            "oos_accuracy": oos_metrics["accuracy"],
            "oos_tpr": oos_metrics["tpr"],
            "oos_tnr": oos_metrics["tnr"],
        })

    fold_df = pd.DataFrame(fold_records)
    summary = {
        "n_splits": n_splits,
        "mean_oos_pseudo_r2": float(fold_df["oos_pseudo_r2"].mean()),
        "sd_oos_pseudo_r2": float(fold_df["oos_pseudo_r2"].std(ddof=1)),
        "mean_oos_auc": float(fold_df["oos_auc"].mean()),
        "sd_oos_auc": float(fold_df["oos_auc"].std(ddof=1)),
        "mean_oos_accuracy": float(fold_df["oos_accuracy"].mean()),
        "mean_oos_tpr": float(fold_df["oos_tpr"].mean()),
        "mean_oos_tnr": float(fold_df["oos_tnr"].mean()),
        "mean_coef_cape": float(fold_df["coef_cape"].mean()),
        "sd_coef_cape": float(fold_df["coef_cape"].std(ddof=1)),
        "mean_coef_real_yield": float(fold_df["coef_real_yield"].mean()),
        "sd_coef_real_yield": float(fold_df["coef_real_yield"].std(ddof=1)),
        "folds": fold_records,
    }
    return summary


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def main() -> None:
    sample = load_pooled_sample()

    # Full-sample reference fit
    full_fit = fit_logit(sample)
    full_params = full_fit.params
    full_pr2 = 1 - (full_fit.llf / full_fit.llnull)
    full_y = sample["q1_member"].astype(int).to_numpy()
    full_p = predict_prob(full_params, sample)
    full_auc = roc_auc_score(full_y, full_p)

    print("=" * 80)
    print("v5 Appendix B addendum: out-of-sample test of the fitted classifier")
    print("=" * 80)
    print(f"Pooled deep-history sample      : n = {len(sample)} cohort-portfolio rows")
    print(f"Start-year range (after filter) : "
          f"{int(sample['start_year'].min())}-{int(sample['start_year'].max())}")
    print(f"Q1 base rate                    : {sample['q1_member'].mean():.3f}")
    print(f"Full-sample McFadden pseudo R^2 : {full_pr2:.4f}")
    print(f"Full-sample AUC (in-sample)     : {full_auc:.4f}")
    print(f"Full-sample coefficients        : "
          f"intercept = {full_params[0]:+.4f}, "
          f"CAPE = {full_params[1]:+.4f}, "
          f"real_yield = {full_params[2]:+.4f}")
    print("-" * 80)

    # Primary temporal split
    primary = temporal_split_report(sample, PRIMARY_CUT, label="Temporal_pre1972")
    sensitivity = temporal_split_report(sample, SENSITIVITY_CUT, label="Temporal_pre1938")

    for rec in (primary, sensitivity):
        print(f"\nSplit: {rec['label']}  (cut at start_year = {rec['cut_year']})")
        print(f"  Train n = {rec['n_train']:>3}  (Q1 share {rec['train_q1_share']:.3f})")
        print(f"  Test  n = {rec['n_test']:>3}  (Q1 share {rec['test_q1_share']:.3f})")
        print(f"  Train coefficients : intercept = {rec['coef_intercept']:+.4f} (SE {rec['se_intercept']:.4f})")
        print(f"                       CAPE      = {rec['coef_cape']:+.4f} (SE {rec['se_cape']:.4f}, z = {rec['z_cape']:+.2f})")
        print(f"                       real_yld  = {rec['coef_real_yield']:+.4f} (SE {rec['se_real_yield']:.4f}, z = {rec['z_real_yield']:+.2f})")
        print(f"  In-sample  pseudo R^2 = {rec['is_pseudo_r2']:.4f}    "
              f"OOS pseudo R^2 = {rec['oos_pseudo_r2']:+.4f}")
        print(f"  In-sample  AUC        = {rec['is_auc']:.4f}    "
              f"OOS AUC        = {rec['oos_auc']:.4f}")
        print(f"  In-sample  acc = {rec['is_accuracy']:.3f}  TPR = {rec['is_tpr']:.3f}  TNR = {rec['is_tnr']:.3f}")
        print(f"  OOS        acc = {rec['oos_accuracy']:.3f}  TPR = {rec['oos_tpr']:.3f}  TNR = {rec['oos_tnr']:.3f}")
        print(f"  IS  confusion : {rec['is_confusion']}")
        print(f"  OOS confusion : {rec['oos_confusion']}")

    # Stratified k-fold CV
    print("-" * 80)
    print("\nStratified 5-fold CV (random seed = {})".format(RANDOM_SEED))
    kfold = kfold_report(sample, n_splits=5)
    print(f"  Mean OOS pseudo R^2 : {kfold['mean_oos_pseudo_r2']:+.4f} "
          f"(SD across folds {kfold['sd_oos_pseudo_r2']:.4f})")
    print(f"  Mean OOS AUC        : {kfold['mean_oos_auc']:.4f} "
          f"(SD across folds {kfold['sd_oos_auc']:.4f})")
    print(f"  Mean OOS accuracy   : {kfold['mean_oos_accuracy']:.3f}")
    print(f"  Mean OOS TPR / TNR  : {kfold['mean_oos_tpr']:.3f} / "
          f"{kfold['mean_oos_tnr']:.3f}")
    print(f"  Mean coef CAPE      : {kfold['mean_coef_cape']:+.4f} "
          f"(SD {kfold['sd_coef_cape']:.4f}) "
          f"-- full-sample {full_params[1]:+.4f}")
    print(f"  Mean coef real_yld  : {kfold['mean_coef_real_yield']:+.4f} "
          f"(SD {kfold['sd_coef_real_yield']:.4f}) "
          f"-- full-sample {full_params[2]:+.4f}")
    for fold in kfold["folds"]:
        print(f"   Fold {fold['fold']}: n_test={fold['n_test']}, "
              f"OOS pseudo R^2 = {fold['oos_pseudo_r2']:+.4f}, "
              f"OOS AUC = {fold['oos_auc']:.4f}, "
              f"acc = {fold['oos_accuracy']:.3f}, "
              f"TPR = {fold['oos_tpr']:.3f}, "
              f"TNR = {fold['oos_tnr']:.3f}, "
              f"coef CAPE = {fold['coef_cape']:+.4f}, "
              f"coef RY = {fold['coef_real_yield']:+.4f}")

    # Persist a compact results table
    rows = []
    for rec in (primary, sensitivity):
        rows.append({
            "split": rec["label"],
            "cut_year": rec["cut_year"],
            "n_train": rec["n_train"],
            "n_test": rec["n_test"],
            "train_q1_share": rec["train_q1_share"],
            "test_q1_share": rec["test_q1_share"],
            "coef_intercept": rec["coef_intercept"],
            "coef_cape": rec["coef_cape"],
            "coef_real_yield": rec["coef_real_yield"],
            "is_pseudo_r2": rec["is_pseudo_r2"],
            "oos_pseudo_r2": rec["oos_pseudo_r2"],
            "is_auc": rec["is_auc"],
            "oos_auc": rec["oos_auc"],
            "is_accuracy": rec["is_accuracy"],
            "is_tpr": rec["is_tpr"],
            "is_tnr": rec["is_tnr"],
            "oos_accuracy": rec["oos_accuracy"],
            "oos_tpr": rec["oos_tpr"],
            "oos_tnr": rec["oos_tnr"],
        })
    rows.append({
        "split": "5fold_CV_mean",
        "cut_year": None,
        "n_train": None,
        "n_test": None,
        "train_q1_share": None,
        "test_q1_share": None,
        "coef_intercept": None,
        "coef_cape": kfold["mean_coef_cape"],
        "coef_real_yield": kfold["mean_coef_real_yield"],
        "is_pseudo_r2": None,
        "oos_pseudo_r2": kfold["mean_oos_pseudo_r2"],
        "is_auc": None,
        "oos_auc": kfold["mean_oos_auc"],
        "is_accuracy": None,
        "is_tpr": None,
        "is_tnr": None,
        "oos_accuracy": kfold["mean_oos_accuracy"],
        "oos_tpr": kfold["mean_oos_tpr"],
        "oos_tnr": kfold["mean_oos_tnr"],
    })
    pd.DataFrame(rows).to_csv(RESULTS_TABLE_PATH, index=False)

    full_record = {
        "full_sample": {
            "n": int(len(sample)),
            "q1_base_rate": float(sample["q1_member"].mean()),
            "coef_intercept": float(full_params[0]),
            "coef_cape": float(full_params[1]),
            "coef_real_yield": float(full_params[2]),
            "is_pseudo_r2": float(full_pr2),
            "in_sample_auc": float(full_auc),
        },
        "primary_split": primary,
        "sensitivity_split": sensitivity,
        "kfold": kfold,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(full_record, indent=2))
    print("-" * 80)
    print(f"Results table saved to: {RESULTS_TABLE_PATH}")
    print(f"Results JSON  saved to: {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()
