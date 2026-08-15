"""
v3 Appendix B: Fitted logistic regression classifier for Q1 cohort membership.

Pooled P3 + P4 specification on the deep-history sample. Q1 membership regressed
on inception US CAPE and inception US real 10-year yield. Reports coefficients,
standard errors, McFadden pseudo R-squared, sensitivity, specificity at the 0.5
threshold, and the decision boundary.

Inputs (relative to thesis root):
    Thesis_Analysis/Data/derived/p3_30yr_quintiles.csv
    Thesis_Analysis/Data/derived/p4_30yr_quintiles.csv
    Thesis_Analysis/Data/derived/macro_context.csv

Outputs:
    Console summary (key statistics)
    thesis_assets/charts/Figure_B_1_decision_boundary.png (decision boundary scatter)

Run from Thesis_Analysis/ directory:
    cd Thesis_Analysis && python3 scripts/v3_appendix_b_fitted_classifier.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths (resolve relative to repository root so the script is portable)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent           # .../Thesis_Analysis/scripts
ANALYSIS_DIR = SCRIPT_DIR.parent                       # .../Thesis_Analysis
REPO_ROOT = ANALYSIS_DIR.parent                        # .../Thesis copy

DATA_DIR = ANALYSIS_DIR / "Data" / "derived"
CHARTS_DIR = ANALYSIS_DIR / "figures"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

P3_PATH = DATA_DIR / "p3_30yr_quintiles.csv"
P4_PATH = DATA_DIR / "p4_30yr_quintiles.csv"
MACRO_PATH = DATA_DIR / "macro_context.csv"
FIGURE_PATH = CHARTS_DIR / "Figure_B_1_decision_boundary.png"

# Deep-history inception window per task spec
DEEP_HISTORY_MIN = 1872
DEEP_HISTORY_MAX = 1995


# ---------------------------------------------------------------------------
# Step 1: Load inputs
# ---------------------------------------------------------------------------
p3 = pd.read_csv(P3_PATH)
p4 = pd.read_csv(P4_PATH)
macro = pd.read_csv(MACRO_PATH)

p3 = p3.assign(portfolio="P3", q1_member=(p3["quintile"] == 1))
p4 = p4.assign(portfolio="P4", q1_member=(p4["quintile"] == 1))

# Macro slice: inception-year US CAPE and US real 10y yield
macro_slice = macro[["year", "us_cape", "us_real_10y_yield"]].copy()
# us_real_10y_yield is stored as a decimal (e.g. 0.023 = 2.3 percentage points).
# Convert to percentage points so the coefficient is interpretable as
# "log-odds change per +1pp in real yield" and matches the v2 framework
# expressed in pp units (1.5 pp / 4.0 pp anchors).
macro_slice["us_real_10y_yield"] = macro_slice["us_real_10y_yield"] * 100.0
macro_slice = macro_slice.rename(
    columns={
        "year": "start_year",
        "us_cape": "inception_us_cape",
        "us_real_10y_yield": "inception_us_real_10y",
    }
)


# ---------------------------------------------------------------------------
# Step 2: Build pooled dataframe (one row per cohort-portfolio pair)
# ---------------------------------------------------------------------------
keep_cols = ["start_year", "portfolio", "q1_member"]
pooled = pd.concat([p3[keep_cols], p4[keep_cols]], ignore_index=True)
pooled = pooled.merge(macro_slice, on="start_year", how="left")


# ---------------------------------------------------------------------------
# Step 3: Restrict to deep-history window and complete cases
# ---------------------------------------------------------------------------
mask_window = (pooled["start_year"] >= DEEP_HISTORY_MIN) & (
    pooled["start_year"] <= DEEP_HISTORY_MAX
)
mask_complete = pooled["inception_us_cape"].notna() & pooled[
    "inception_us_real_10y"
].notna()

# Diagnostic counts before filtering
n_before = len(pooled[mask_window])
sample = pooled[mask_window & mask_complete].copy().reset_index(drop=True)
n_after = len(sample)

dropped = pooled[mask_window & ~mask_complete]
dropped_years = sorted(dropped["start_year"].unique().tolist())


# ---------------------------------------------------------------------------
# Step 4: Fit pooled logistic regression
# Specification: q1_member ~ inception_us_cape + inception_us_real_10y
# ---------------------------------------------------------------------------
y = sample["q1_member"].astype(int).to_numpy()
X = sample[["inception_us_cape", "inception_us_real_10y"]].to_numpy()
X_with_const = sm.add_constant(X, has_constant="add")

model = sm.Logit(y, X_with_const)
result = model.fit(disp=False, maxiter=200)

intercept, beta_cape, beta_real_yield = result.params
se_intercept, se_cape, se_real_yield = result.bse
ll_full = result.llf
ll_null = result.llnull
mcfadden_pr2 = 1 - (ll_full / ll_null)


# ---------------------------------------------------------------------------
# Step 5: Classification metrics at p = 0.5
# ---------------------------------------------------------------------------
phat = result.predict(X_with_const)
yhat = (phat >= 0.5).astype(int)

tp = int(((yhat == 1) & (y == 1)).sum())
tn = int(((yhat == 0) & (y == 0)).sum())
fp = int(((yhat == 1) & (y == 0)).sum())
fn = int(((yhat == 0) & (y == 1)).sum())

sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
accuracy = (tp + tn) / len(y)


# ---------------------------------------------------------------------------
# Step 6: Decision boundary
#   intercept + b_cape * CAPE + b_real * RY = 0
#   => CAPE = -(intercept + b_real * RY) / b_cape  (when b_cape != 0)
# ---------------------------------------------------------------------------
def cape_on_boundary(real_yield: float) -> float:
    return -(intercept + beta_real_yield * real_yield) / beta_cape


def real_yield_on_boundary(cape: float) -> float:
    return -(intercept + beta_cape * cape) / beta_real_yield


# v2 framework anchor points
V2_CAPE_BANDS = (12.0, 20.0)
V2_REAL_YIELD_BANDS = (1.5, 4.0)

cape_at_v2_real_low = cape_on_boundary(V2_REAL_YIELD_BANDS[0])
cape_at_v2_real_high = cape_on_boundary(V2_REAL_YIELD_BANDS[1])
ry_at_v2_cape_low = real_yield_on_boundary(V2_CAPE_BANDS[0])
ry_at_v2_cape_high = real_yield_on_boundary(V2_CAPE_BANDS[1])


# ---------------------------------------------------------------------------
# Step 7: Check v2 corner points against the fitted classifier
# Corner (CAPE=20, RY=1.5) is the v2 "Adverse" corner expected to lie in Q1 region
# Corner (CAPE=12, RY=4.0) is the v2 "Benign" corner expected to lie in non-Q1
# ---------------------------------------------------------------------------
def predict_prob(cape: float, real_yield: float) -> float:
    z = intercept + beta_cape * cape + beta_real_yield * real_yield
    return 1.0 / (1.0 + np.exp(-z))


corners = {
    "v2 Adverse  (CAPE=20, RY=1.5)": predict_prob(20.0, 1.5),
    "v2 Benign   (CAPE=12, RY=4.0)": predict_prob(12.0, 4.0),
    "v2 Mid-high (CAPE=20, RY=4.0)": predict_prob(20.0, 4.0),
    "v2 Mid-low  (CAPE=12, RY=1.5)": predict_prob(12.0, 1.5),
}


# ---------------------------------------------------------------------------
# Step 8: Console summary
# ---------------------------------------------------------------------------
print("=" * 78)
print("Appendix B: pooled logistic regression  -  Q1 membership classifier")
print("=" * 78)
print(f"Deep-history window:        {DEEP_HISTORY_MIN}-{DEEP_HISTORY_MAX} inception years")
print(f"Cohort-portfolio rows in window:                  {n_before}")
print(f"Rows with complete CAPE and real-yield:           {n_after}")
print(f"Dropped (incomplete macro): {dropped_years}")
print(f"Q1 share in fitted sample:  {y.mean():.3f}  ({int(y.sum())} of {len(y)})")
print("-" * 78)
print("Parameter estimates (statsmodels Logit)")
print(f"  Intercept                {intercept:+.4f}   SE {se_intercept:.4f}")
print(f"  CAPE                     {beta_cape:+.4f}   SE {se_cape:.4f}")
print(f"  Real 10y yield (pp)      {beta_real_yield:+.4f}   SE {se_real_yield:.4f}")
print("-" * 78)
print(f"Log-likelihood (full):     {ll_full:.3f}")
print(f"Log-likelihood (null):     {ll_null:.3f}")
print(f"McFadden pseudo R-squared: {mcfadden_pr2:.3f}")
print("-" * 78)
print(f"Confusion matrix at p=0.5    (Q1 = positive)")
print(f"             pred Q1   pred non-Q1")
print(f"actual Q1   {tp:>7}      {fn:>7}")
print(f"actual non  {fp:>7}      {tn:>7}")
print(f"Sensitivity (TPR):         {sensitivity:.3f}")
print(f"Specificity (TNR):         {specificity:.3f}")
print(f"Overall accuracy:          {accuracy:.3f}")
print("-" * 78)
print("Decision boundary (logit = 0)")
print(f"  CAPE  at RY=1.5pp:       {cape_at_v2_real_low:.2f}")
print(f"  CAPE  at RY=4.0pp:       {cape_at_v2_real_high:.2f}")
print(f"  RY    at CAPE=12:        {ry_at_v2_cape_low:.2f} pp")
print(f"  RY    at CAPE=20:        {ry_at_v2_cape_high:.2f} pp")
print("-" * 78)
print("Predicted Q1 probability at v2 framework corners")
for label, prob in corners.items():
    flag = "Q1 region" if prob >= 0.5 else "non-Q1"
    print(f"  {label}:  p = {prob:.3f}   [{flag}]")
print("=" * 78)


# ---------------------------------------------------------------------------
# Step 9: Figure B.1 -- scatter with decision boundary
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=130)

q1 = sample[sample["q1_member"]]
nonq1 = sample[~sample["q1_member"]]

ax.scatter(
    nonq1["inception_us_real_10y"],
    nonq1["inception_us_cape"],
    s=28,
    alpha=0.45,
    color="#5b8def",
    label=f"Non-Q1 cohort-portfolios (n={len(nonq1)})",
    edgecolor="white",
    linewidth=0.4,
)
ax.scatter(
    q1["inception_us_real_10y"],
    q1["inception_us_cape"],
    s=44,
    alpha=0.85,
    color="#d04545",
    label=f"Q1 cohort-portfolios (n={len(q1)})",
    edgecolor="white",
    linewidth=0.6,
)

# Boundary line over observed real-yield range
ry_grid = np.linspace(
    sample["inception_us_real_10y"].min() - 0.5,
    sample["inception_us_real_10y"].max() + 0.5,
    200,
)
cape_boundary = np.array([cape_on_boundary(r) for r in ry_grid])
ax.plot(
    ry_grid,
    cape_boundary,
    color="black",
    linestyle="--",
    linewidth=1.4,
    label="Decision boundary (p = 0.5)",
)

# v2 threshold reference lines
ax.axhline(V2_CAPE_BANDS[0], color="grey", linestyle=":", linewidth=0.8)
ax.axhline(V2_CAPE_BANDS[1], color="grey", linestyle=":", linewidth=0.8)
ax.axvline(V2_REAL_YIELD_BANDS[0], color="grey", linestyle=":", linewidth=0.8)
ax.axvline(V2_REAL_YIELD_BANDS[1], color="grey", linestyle=":", linewidth=0.8)
ax.text(
    V2_CAPE_BANDS[1] + 0.0,
    sample["inception_us_real_10y"].max() + 0.0,
    "",
)

ax.set_xlabel("Inception US real 10-year yield (percentage points)")
ax.set_ylabel("Inception US CAPE")
ax.set_title(
    "Figure B.1  Fitted Q1 classifier:\n"
    "pooled P3 + P4, deep-history sample"
)
ax.set_ylim(bottom=max(0, sample["inception_us_cape"].min() - 2))
ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
ax.grid(True, alpha=0.25, linestyle=":")

fig.tight_layout()
fig.savefig(FIGURE_PATH, dpi=140, bbox_inches="tight")
plt.close(fig)
print(f"Figure saved to: {FIGURE_PATH}")
