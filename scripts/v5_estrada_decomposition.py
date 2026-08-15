"""
v5_estrada_decomposition.py

Estrada (2021) order-versus-magnitude decomposition for the four binding cohorts.

Purpose: formalise the load-bearing claim that "sequence-of-returns risk is
established in retirement year one" by separating each binding cohort's failure
attribution into an order component (the realised ordering is the rare bad
case) and a magnitude component (average returns over the 30-year horizon are
too low to support the SAFEMAX rate under any ordering).

Method:
    For each binding cohort (1910 P3, 1929 P4, 1966 P4, 1973 P2):
        1. Extract the actual 30-year real-return sequence.
        2. Verify the engine reproduces the canonical SAFEMAX (the rate at
           which the actual ordering just survives; +1bp depletes).
        3. Draw B = 10,000 random permutations of the 30-year sequence.
        4. Apply simulate_window_vectorized at the cohort's SAFEMAX to each
           permutation.
        5. Record the depletion frequency.

Interpretation:
    Depletion frequency < 0.20   -> sequence-driven (the actual order is the
                                    unusually bad case; most orderings survive)
    Depletion frequency > 0.50   -> magnitude-driven (most orderings fail
                                    regardless of order)
    Depletion frequency 0.20-0.50 -> mixed

A note on the test at SAFEMAX. The cohort's actual sequence just barely
survives at its SAFEMAX (terminal close to zero), and fails at SAFEMAX + 1bp.
Under permutation, the multiset of returns is preserved, so the arithmetic and
geometric means are identical to the actual sequence. What varies is the order.
The depletion frequency therefore isolates the contribution of order in
isolation from average-return level.

Cohort SAFEMAX values are pulled from Compendium File 2 (Anchor Cohort
Dossier) v2 corrected and Compendium File 13 (Cross-Cutting Synthesis) v2
corrected, with engine confirmation in the run log below.

Engine version: 1.3 (swr_engine.py). Pure functions only, no engine
modifications.

Output:
    v5_estrada_results.csv               -- per-cohort depletion frequencies
                                            (written to Thesis copy root)

Run from Thesis_Analysis/:
    python scripts/v5_estrada_decomposition.py

Reproducibility: fixed numpy seed (20260512). B = 10,000.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from swr_engine import simulate_window_vectorized, ENGINE_VERSION


# =========================================================================
# CONFIGURATION
# =========================================================================

THESIS_ROOT = THIS_DIR.parent.parent  # Thesis copy/
ANALYSIS_ROOT = THIS_DIR.parent       # Thesis_Analysis/
PORTFOLIO_CSV = ANALYSIS_ROOT / "Data" / "derived" / "portfolios_real_annual.csv"
RESULTS_CSV = ANALYSIS_ROOT / "results" / "v5_estrada_results.csv"

# Permutation budget. 10,000 gives a standard error of ~0.005 on a
# 0.5-probability event, which is well below the 0.20 / 0.50 classification
# thresholds.
B = 10_000

# Reproducibility seed. Today's date 2026-05-12 -> 20260512.
SEED = 20260512

INITIAL_BALANCE = 1_000_000.0
HORIZON = 30
FEE = 0.0

# The four binding cohorts. SAFEMAX values are canonical (0bp fee, 30y horizon)
# from the compendium and reconfirmed by the engine on the actual sequence
# below. The 1929 entry is included for the canonical Bengen-anchor pair as a
# narrative-binding cohort rather than a strict Q1 binder; its swr_safemax of
# 4.94% is verified in Compendium File 2 v2 (P4 1929 dossier).
BINDING_COHORTS = [
    {
        "cohort": "1910",
        "portfolio": "p3",
        "portfolio_label": "P3 (UK pure equity, real GBP)",
        "start_year": 1910,
        "safemax": 0.0324,
        "role": "P3 Q1 SWR floor binding cohort",
    },
    {
        "cohort": "1929",
        "portfolio": "p4",
        "portfolio_label": "P4 (US 60/40, real USD)",
        "start_year": 1929,
        "safemax": 0.0494,
        "role": "Bengen-era Great Depression anchor (P4 Q2, narrative binder)",
    },
    {
        "cohort": "1966",
        "portfolio": "p4",
        "portfolio_label": "P4 (US 60/40, real USD)",
        "start_year": 1966,
        "safemax": 0.0375,
        "role": "P4 Q1 SWR floor binding cohort (US stagflation)",
    },
    {
        "cohort": "1973",
        "portfolio": "p2",
        "portfolio_label": "P2 (modern UK 60/40, real GBP)",
        "start_year": 1973,
        "safemax": 0.0381,
        "role": "P2 Q1 SWR floor binding cohort (1973-74 stagflation)",
    },
]


# =========================================================================
# CORE
# =========================================================================

def load_cohort_returns(returns_df: pd.DataFrame,
                        portfolio: str,
                        start_year: int,
                        horizon: int) -> np.ndarray:
    """Extract the contiguous 30-year real-return sequence for a cohort."""
    window = returns_df.loc[start_year:start_year + horizon - 1, portfolio]
    if window.isna().any():
        raise ValueError(
            f"NaN in returns window for portfolio={portfolio}, "
            f"start={start_year}, horizon={horizon}"
        )
    return window.values.astype(np.float64)


def confirm_safemax(returns: np.ndarray,
                    safemax: float,
                    horizon: int,
                    fee: float,
                    initial_balance: float) -> dict:
    """Engine confirmation that the actual sequence just survives at SAFEMAX
    and depletes at SAFEMAX + 1bp. Returns a dict of diagnostics."""
    swrs = np.array([safemax, safemax + 0.0001], dtype=np.float64)
    success, terminal, survival = simulate_window_vectorized(
        returns, swrs, initial_balance, horizon, fee
    )
    return {
        "actual_succeeds_at_safemax": bool(success[0]),
        "actual_terminal_at_safemax": float(terminal[0]),
        "actual_succeeds_at_safemax_plus_1bp": bool(success[1]),
        "actual_survival_at_safemax_plus_1bp": int(survival[1]),
    }


def run_permutation_test(returns: np.ndarray,
                         safemax: float,
                         horizon: int,
                         fee: float,
                         initial_balance: float,
                         B: int,
                         rng: np.random.Generator) -> dict:
    """Estrada permutation test. For B permutations of the actual return
    sequence, simulate the engine at the SAFEMAX rate and count failures.

    Returns a dict with per-permutation statistics.
    """
    swr_array = np.array([safemax], dtype=np.float64)
    n_fail = 0
    n_terminal_zero_survivors = 0  # survivors with terminal exactly 0 (boundary)
    terminals = np.empty(B, dtype=np.float64)
    survivals = np.empty(B, dtype=np.int32)

    for b in range(B):
        # Permute in-place on a copy.
        permuted = rng.permutation(returns)
        success, terminal, survival = simulate_window_vectorized(
            permuted, swr_array, initial_balance, horizon, fee
        )
        terminals[b] = terminal[0]
        survivals[b] = int(survival[0])
        if not success[0]:
            n_fail += 1
        elif terminal[0] == 0.0:
            n_terminal_zero_survivors += 1

    depletion_freq = n_fail / B
    return {
        "B": B,
        "n_fail": int(n_fail),
        "depletion_freq": float(depletion_freq),
        "mean_terminal": float(terminals.mean()),
        "median_terminal": float(np.median(terminals)),
        "mean_survival_among_failures": (
            float(survivals[survivals < horizon].mean())
            if n_fail > 0 else float("nan")
        ),
    }


def classify(depletion_freq: float) -> str:
    """Apply the standard order-vs-magnitude classification thresholds."""
    if depletion_freq < 0.20:
        return "sequence-driven"
    if depletion_freq > 0.50:
        return "magnitude-driven"
    return "mixed"


# =========================================================================
# MAIN
# =========================================================================

def main():
    print("=" * 78)
    print("Estrada (2021) order-vs-magnitude decomposition")
    print(f"Engine version: {ENGINE_VERSION}")
    print(f"Permutations per cohort: B = {B:,}")
    print(f"Seed: {SEED}")
    print(f"Returns file: {PORTFOLIO_CSV}")
    print("=" * 78)

    returns_df = pd.read_csv(PORTFOLIO_CSV).set_index("year")

    rng = np.random.default_rng(SEED)
    rows = []

    for spec in BINDING_COHORTS:
        print(f"\n--- {spec['cohort']} {spec['portfolio_label']} ---")
        print(f"    Role: {spec['role']}")
        print(f"    Calendar window: {spec['start_year']} to "
              f"{spec['start_year'] + HORIZON - 1}")
        print(f"    SAFEMAX (canonical, 0bp): {spec['safemax']:.4f}")

        returns = load_cohort_returns(
            returns_df, spec["portfolio"], spec["start_year"], HORIZON
        )
        arith_mean = float(returns.mean())
        geo_mean = float(np.exp(np.log1p(returns).mean()) - 1.0)
        sd = float(returns.std(ddof=1))

        print(
            f"    Arith mean return: {arith_mean:+.4f}; "
            f"Geo mean: {geo_mean:+.4f}; "
            f"SD: {sd:.4f}"
        )

        diag = confirm_safemax(
            returns, spec["safemax"], HORIZON, FEE, INITIAL_BALANCE
        )
        print(
            f"    Actual sequence at SAFEMAX: "
            f"survives={diag['actual_succeeds_at_safemax']}, "
            f"terminal={diag['actual_terminal_at_safemax']:.2f}"
        )
        print(
            f"    Actual sequence at SAFEMAX+1bp: "
            f"survives={diag['actual_succeeds_at_safemax_plus_1bp']}, "
            f"survival={diag['actual_survival_at_safemax_plus_1bp']}y"
        )
        assert diag["actual_succeeds_at_safemax"], (
            f"Engine disagrees with declared SAFEMAX for {spec['cohort']}"
        )

        perm = run_permutation_test(
            returns, spec["safemax"], HORIZON, FEE, INITIAL_BALANCE, B, rng
        )
        classification = classify(perm["depletion_freq"])
        # Standard error on the depletion frequency under iid Bernoulli.
        p = perm["depletion_freq"]
        se = (p * (1 - p) / B) ** 0.5

        print(
            f"    Permutation depletion frequency: "
            f"{perm['depletion_freq']:.4f} +/- {se:.4f} "
            f"(n_fail = {perm['n_fail']:,} of {B:,})"
        )
        print(
            f"    Mean terminal across permutations: "
            f"{perm['mean_terminal']:,.0f}; "
            f"median: {perm['median_terminal']:,.0f}"
        )
        print(f"    Classification: {classification}")

        rows.append({
            "cohort": spec["cohort"],
            "portfolio": spec["portfolio"].upper(),
            "portfolio_label": spec["portfolio_label"],
            "start_year": spec["start_year"],
            "horizon": HORIZON,
            "fee_bp": int(FEE * 10000),
            "safemax": spec["safemax"],
            "arith_mean_real_return": round(arith_mean, 6),
            "geo_mean_real_return": round(geo_mean, 6),
            "sd_real_return": round(sd, 6),
            "actual_terminal_at_safemax": round(
                diag["actual_terminal_at_safemax"], 2
            ),
            "B": B,
            "n_fail": perm["n_fail"],
            "depletion_freq": round(perm["depletion_freq"], 4),
            "depletion_freq_se": round(se, 4),
            "mean_terminal_permuted": round(perm["mean_terminal"], 2),
            "median_terminal_permuted": round(perm["median_terminal"], 2),
            "classification": classification,
            "role": spec["role"],
        })

    results = pd.DataFrame(rows)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)

    print("\n" + "=" * 78)
    print("Summary")
    print("=" * 78)
    print(results[[
        "cohort", "portfolio", "safemax", "depletion_freq",
        "classification"
    ]].to_string(index=False))
    print(f"\nResults written to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
