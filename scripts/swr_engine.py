"""
swr_engine.py

Sustainable Withdrawal Rate (SWR) simulation engine for the UK FIRE thesis.

Phase 2 entry point. Pure functions for:
  - Single-window simulation (annual, fixed-real withdrawal rule by default).
  - Vectorized grid search over (portfolio, start_year, horizon, swr_rate, fee)
    producing the primary cache.
  - Per-window summary derivation from the grid cache.
  - Year-by-year trajectory production for representative SWRs.
  - Start-year macro context table assembly.

Methodology and parameter rationale: see MTSD Section 5 (Methodology & Parameters).
Data source documentation: see Data_Legend_v4.md and Derived_Data_Dictionary.md.

Engine inputs are PRE-DEFLATED REAL ANNUAL RETURNS. The simulation does no
inflation handling internally; the year flow is:

    Start of year t:
        Attempt to withdraw fixed real amount.
        If balance < withdrawal: failure event. Survival duration recorded as t
            (number of complete years successfully behind us). Balance set to 0.
        Else: balance -= withdrawal; balance *= (1 + real_return_t - fee).

    End of horizon: terminal_real = end-of-final-year balance (0 if depleted).

Engine version: 1.3
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd


# =========================================================================
# CONSTANTS AND DEFAULTS
# =========================================================================

ENGINE_VERSION = "1.3"  # 1.3: pre-1987 UK RPI YoY splice via agg_eoy_UKRPI_spliced (driver-supplied)

# 1.00% to 10.00% in 0.01% steps.
# np.arange has float drift; explicitly round to 4 decimal places.
DEFAULT_SWR_GRID = np.round(np.arange(0.0100, 0.1001, 0.0001), 4)

# Fee sensitivity: 0 bp baseline, 15 bp typical UCITS ETF, 30 bp upper-end fund.
DEFAULT_FEE_LEVELS = (0.0, 0.0015, 0.0030)

# Standard FIRE horizon set + PWR (PWR is computed as a property of every
# horizon, not a separate horizon).
DEFAULT_HORIZONS = (30, 35, 40, 45, 50, 55, 60)

# SWRs at which we record full year-by-year trajectories.
DEFAULT_REPRESENTATIVE_SWRS = (0.030, 0.035, 0.040, 0.045, 0.050)

# Initial portfolio notional. Math is scale-invariant; value chosen for
# readability of trajectory plots in pounds.
DEFAULT_INITIAL_BALANCE = 1_000_000.0


# =========================================================================
# WITHDRAWAL RULES
# =========================================================================

def fixed_real_withdrawal(initial_balance: float,
                          swr_rate: float,
                          year_index: int,
                          current_balance: float,
                          history: dict) -> float:
    """
    Fixed-real (RPI-indexed in nominal terms; constant in real terms) rule.

    Because the engine receives pre-deflated real returns, the real withdrawal
    is constant across years. The signature accepts year_index, current_balance,
    and history to support future state-dependent rules (e.g. Guyton-Klinger)
    without changing the engine API.
    """
    return initial_balance * swr_rate


# =========================================================================
# SIMULATION CORES
# =========================================================================

def simulate_window_vectorized(returns_array: np.ndarray,
                               swr_rates: np.ndarray,
                               initial_balance: float,
                               horizon: int,
                               fee: float) -> tuple:
    """
    Vectorized hot path: simulate one return-history window across all SWR
    rates simultaneously. Hardcodes the fixed-real rule for speed.

    Parameters
    ----------
    returns_array : 1D float array, length >= horizon. Annual real returns.
    swr_rates     : 1D float array of SWR rates (decimals).
    initial_balance : starting portfolio notional.
    horizon       : number of years to simulate.
    fee           : annual fee drag (decimal). Subtracted additively from
                    each year's return.

    Returns
    -------
    success           : bool array of length len(swr_rates).
    terminal_real     : float array. End-of-horizon balance (0 if depleted).
    survival_duration : int array. Years completed before failure, or
                        horizon for survivors.
    """
    n_rates = len(swr_rates)

    # Per-rate state arrays.
    balance = np.full(n_rates, initial_balance, dtype=np.float64)
    failed_at_year = np.full(n_rates, -1, dtype=np.int32)  # -1 = still alive

    # Constant fixed-real withdrawal (one number per SWR rate).
    withdrawals = swr_rates * initial_balance

    # Apply fee additively to each year's return (industry convention at the
    # 15-30 bp scales we examine; see methodology section).
    eff_returns = returns_array[:horizon] - fee

    for t in range(horizon):
        # Identify rates that just failed: still alive but cannot make this
        # withdrawal.
        still_alive = (failed_at_year == -1)
        cannot_withdraw = balance < withdrawals
        new_failures = still_alive & cannot_withdraw
        failed_at_year = np.where(new_failures, t, failed_at_year)

        # Recompute alive mask after marking new failures.
        still_alive = (failed_at_year == -1)

        # For still-alive paths: withdraw and apply this year's effective return.
        # For failed paths: balance is forced to 0 (whether previously failed
        # or just failed this iteration).
        balance = np.where(
            still_alive,
            (balance - withdrawals) * (1.0 + eff_returns[t]),
            0.0,
        )

    success = (failed_at_year == -1)
    survival_duration = np.where(success, horizon, failed_at_year).astype(np.int32)
    terminal_real = balance.astype(np.float64)

    return success, terminal_real, survival_duration


def simulate_window(returns_series: pd.Series,
                    swr_rate: float,
                    initial_balance: float,
                    horizon: int,
                    fee: float = 0.0,
                    withdrawal_rule: Callable = fixed_real_withdrawal) -> dict:
    """
    Reference single-window simulator with full year-by-year balance path
    and pluggable withdrawal rule. Slower than the vectorized variant; used
    for trajectory production, validation, and prototyping future rules.

    Parameters
    ----------
    returns_series  : pandas Series of real annual returns indexed by year.
                      Must have at least `horizon` entries from the start.
    swr_rate        : initial withdrawal rate (decimal).
    initial_balance : starting portfolio notional.
    horizon         : number of years to simulate.
    fee             : annual fee drag (decimal).
    withdrawal_rule : callable matching `fixed_real_withdrawal` signature.

    Returns
    -------
    dict with keys:
        success           (bool)
        terminal_real     (float)
        survival_duration (int)
        balance_path      (list, length horizon+1, balance at start of each
                           year plus final end-of-horizon balance)
        withdrawal_path   (list, length horizon, requested withdrawal each
                           year; recorded even when it cannot be paid)
    """
    if len(returns_series) < horizon:
        raise ValueError(
            f"Returns series has {len(returns_series)} entries, need {horizon}"
        )

    returns_array = np.asarray(returns_series.values[:horizon], dtype=np.float64)

    balance = float(initial_balance)
    # balance_path[t] = balance at start of year t (before withdrawal).
    # Final entry = balance at end of last year.
    balance_path = [balance]
    withdrawal_path = []
    history = {"withdrawals": [], "returns": [], "balances": [balance]}
    failed_at_year = -1

    for t in range(horizon):
        if failed_at_year != -1:
            # Already failed; trace zero balance forward.
            balance_path.append(0.0)
            withdrawal_path.append(0.0)
            continue

        # Determine withdrawal for this year.
        withdrawal = withdrawal_rule(
            initial_balance, swr_rate, t, balance, history
        )
        withdrawal_path.append(withdrawal)
        history["withdrawals"].append(withdrawal)

        # Failure check.
        if balance < withdrawal:
            failed_at_year = t
            balance = 0.0
            balance_path.append(0.0)
            history["balances"].append(balance)
            continue

        # Withdraw, apply effective return, advance.
        balance -= withdrawal
        eff_return = returns_array[t] - fee
        balance *= (1.0 + eff_return)
        history["returns"].append(eff_return)
        history["balances"].append(balance)
        balance_path.append(balance)

    success = (failed_at_year == -1)
    survival_duration = horizon if success else failed_at_year
    terminal_real = balance if success else 0.0

    return {
        "success": success,
        "terminal_real": terminal_real,
        "survival_duration": survival_duration,
        "balance_path": balance_path,
        "withdrawal_path": withdrawal_path,
    }


# =========================================================================
# WINDOW DISCOVERY
# =========================================================================

def find_valid_start_years(returns_series: pd.Series, horizon: int) -> list:
    """
    Identify start years for which a complete contiguous window of length
    `horizon` exists in the (non-NaN) data.

    Per MTSD: incomplete windows are dropped. A window is valid if every year
    from start to start+horizon-1 has a non-NaN return.
    """
    valid = returns_series.dropna().sort_index()
    if len(valid) < horizon:
        return []

    valid_years = valid.index.values
    valid_set = set(int(y) for y in valid_years)
    max_year = int(valid_years.max())

    starts = []
    for start in valid_years:
        start_int = int(start)
        end_int = start_int + horizon - 1
        if end_int > max_year:
            continue
        # Contiguous coverage check.
        expected = set(range(start_int, end_int + 1))
        if expected.issubset(valid_set):
            starts.append(start_int)

    return starts


# =========================================================================
# GRID SIMULATION (PRIMARY CACHE PRODUCER)
# =========================================================================

def simulate_grid(portfolio_returns: Mapping[str, pd.Series],
                  swr_grid: np.ndarray = None,
                  fees: Iterable[float] = None,
                  horizons: Iterable[int] = None,
                  initial_balance: float = DEFAULT_INITIAL_BALANCE,
                  verbose: bool = True) -> pd.DataFrame:
    """
    Run the full simulation grid:
        every (portfolio x fee x horizon x start_year x swr_rate)

    Returns a long-format DataFrame with columns:
        portfolio (str), fee (float), start_year (int), horizon (int),
        swr_rate (float), success (bool), terminal_real (float),
        survival_duration (int)

    The cache is large (millions of rows for our standard configuration) but
    enables every downstream Tables A and B variant, success-rate curves at
    arbitrary thresholds, and terminal-value distributions at any SWR without
    re-simulation. See MTSD Open Questions for the cache-design rationale.
    """
    if swr_grid is None:
        swr_grid = DEFAULT_SWR_GRID
    if fees is None:
        fees = DEFAULT_FEE_LEVELS
    if horizons is None:
        horizons = DEFAULT_HORIZONS

    swr_array = np.asarray(swr_grid, dtype=np.float64)
    n_swrs = len(swr_array)

    # Accumulate arrays per (portfolio, fee, horizon, start_year) block;
    # concatenate at the end. Avoids per-row dict appends at the 4M+ scale.
    chunks_portfolio = []
    chunks_fee = []
    chunks_start_year = []
    chunks_horizon = []
    chunks_swr_rate = []
    chunks_success = []
    chunks_terminal_real = []
    chunks_survival = []

    for portfolio_code, returns in portfolio_returns.items():
        if verbose:
            print(f"\n=== Portfolio {portfolio_code} ===")
        valid = returns.dropna().sort_index()

        for fee in fees:
            for horizon in horizons:
                start_years = find_valid_start_years(returns, horizon)
                if verbose:
                    print(
                        f"  fee={fee:.4f}  horizon={horizon}  "
                        f"-> {len(start_years)} windows"
                    )

                for start_year in start_years:
                    end_year = start_year + horizon - 1
                    window_returns = valid.loc[start_year:end_year].values
                    # Defensive length check; should always hold given
                    # find_valid_start_years.
                    if len(window_returns) != horizon:
                        raise RuntimeError(
                            f"Window length mismatch: portfolio={portfolio_code}, "
                            f"start={start_year}, horizon={horizon}, "
                            f"got {len(window_returns)}"
                        )

                    success, terminal_real, survival = simulate_window_vectorized(
                        window_returns, swr_array, initial_balance, horizon, fee
                    )

                    chunks_portfolio.append(np.full(n_swrs, portfolio_code, dtype=object))
                    chunks_fee.append(np.full(n_swrs, fee, dtype=np.float64))
                    chunks_start_year.append(np.full(n_swrs, start_year, dtype=np.int32))
                    chunks_horizon.append(np.full(n_swrs, horizon, dtype=np.int32))
                    chunks_swr_rate.append(swr_array.copy())
                    chunks_success.append(success)
                    chunks_terminal_real.append(terminal_real)
                    chunks_survival.append(survival)

    # Build DataFrame from concatenated arrays.
    df = pd.DataFrame({
        "portfolio": np.concatenate(chunks_portfolio),
        "fee": np.concatenate(chunks_fee),
        "start_year": np.concatenate(chunks_start_year),
        "horizon": np.concatenate(chunks_horizon),
        "swr_rate": np.concatenate(chunks_swr_rate),
        "success": np.concatenate(chunks_success),
        "terminal_real": np.concatenate(chunks_terminal_real),
        "survival_duration": np.concatenate(chunks_survival),
    })

    if verbose:
        print(f"\nTotal grid rows: {len(df):,}")

    return df


# =========================================================================
# PER-WINDOW SUMMARY
# =========================================================================

def compute_summary(grid_df: pd.DataFrame,
                    initial_balance: float = DEFAULT_INITIAL_BALANCE,
                    pwr_swr_grid: np.ndarray = None) -> pd.DataFrame:
    """
    Collapse the full grid to a per-window summary table.

    For each (portfolio, fee, start_year, horizon):
        swr_safemax        : max SWR rate at which the window survives the
                              full horizon. NaN -> 0.0 if no rate succeeds.
        pwr_safemax        : max SWR rate at which terminal_real >=
                              initial_balance (capital preservation test).
                              NaN -> 0.0 if no rate preserves capital.
        terminal_at_4pct   : terminal_real at swr_rate == 0.04 (quintile
                              ranking input).
        survival_at_4pct   : survival_duration at swr_rate == 0.04.
        infeasible_at_min  : True if even the lowest grid rate fails.

    Returns
    -------
    DataFrame indexed by (portfolio, fee, start_year, horizon), reset to
    columns.
    """
    keys = ["portfolio", "fee", "start_year", "horizon"]

    # swr_safemax: max swr_rate over rows where success == True.
    successful = grid_df.loc[grid_df["success"]]
    swr_safemax = (
        successful.groupby(keys, observed=True)["swr_rate"].max().rename("swr_safemax")
    )

    # pwr_safemax: max swr_rate where terminal_real >= initial_balance.
    # Note: terminal_real is 0 for failed windows, so failures auto-excluded.
    capital_preserved = grid_df.loc[grid_df["terminal_real"] >= initial_balance]
    pwr_safemax = (
        capital_preserved.groupby(keys, observed=True)["swr_rate"].max().rename("pwr_safemax")
    )

    # 4% slice: floating-point match using a tight tolerance.
    four_pct_mask = np.isclose(grid_df["swr_rate"], 0.04, atol=1e-8)
    four_pct = grid_df.loc[four_pct_mask].set_index(keys)
    terminal_at_4pct = four_pct["terminal_real"].rename("terminal_at_4pct")
    survival_at_4pct = four_pct["survival_duration"].rename("survival_at_4pct")

    # Infeasibility flag: did even the smallest grid rate fail?
    min_swr = grid_df["swr_rate"].min()
    min_swr_mask = np.isclose(grid_df["swr_rate"], min_swr, atol=1e-8)
    min_slice = grid_df.loc[min_swr_mask].set_index(keys)
    infeasible_at_min = (~min_slice["success"]).rename("infeasible_at_min_swr")

    summary = pd.concat(
        [swr_safemax, pwr_safemax, terminal_at_4pct, survival_at_4pct, infeasible_at_min],
        axis=1,
    )
    summary["swr_safemax"] = summary["swr_safemax"].fillna(0.0)
    summary["pwr_safemax"] = summary["pwr_safemax"].fillna(0.0)
    summary["infeasible_at_min_swr"] = summary["infeasible_at_min_swr"].fillna(False)

    return summary.reset_index()


# =========================================================================
# TRAJECTORIES (REPRESENTATIVE SWRs)
# =========================================================================

def compute_trajectories(portfolio_returns: Mapping[str, pd.Series],
                         representative_swrs: Iterable[float] = None,
                         fees: Iterable[float] = (0.0,),
                         horizons: Iterable[int] = None,
                         initial_balance: float = DEFAULT_INITIAL_BALANCE,
                         verbose: bool = True) -> pd.DataFrame:
    """
    Year-by-year balance trajectories for every (portfolio x fee x horizon x
    start_year x representative_swr) combination. Long format, one row per
    year offset within each window.

    Default fees = (0.0,) only. Trajectories at non-zero fees are runnable on
    demand; default is the headline view.

    Returns columns:
        portfolio (str), fee (float), start_year (int), horizon (int),
        swr_rate (float), year_offset (int), balance (float),
        withdrawal (float)

    year_offset semantics:
        0           = balance at start of year 1, before first withdrawal
                       (== initial_balance)
        t in 1..H-1 = balance at start of year t+1, before that year's
                       withdrawal
        H           = balance at end of year H (terminal)
    """
    if representative_swrs is None:
        representative_swrs = DEFAULT_REPRESENTATIVE_SWRS
    if horizons is None:
        horizons = DEFAULT_HORIZONS

    chunks = []

    for portfolio_code, returns in portfolio_returns.items():
        if verbose:
            print(f"\n=== Trajectories: {portfolio_code} ===")
        valid = returns.dropna().sort_index()

        for fee in fees:
            for horizon in horizons:
                start_years = find_valid_start_years(returns, horizon)
                if verbose:
                    print(
                        f"  fee={fee:.4f}  horizon={horizon}  "
                        f"-> {len(start_years)} windows"
                    )

                for start_year in start_years:
                    end_year = start_year + horizon - 1
                    window = valid.loc[start_year:end_year]

                    for swr in representative_swrs:
                        result = simulate_window(
                            window, swr, initial_balance, horizon, fee
                        )
                        balance_path = result["balance_path"]
                        withdrawal_path = result["withdrawal_path"]

                        n_points = len(balance_path)  # horizon + 1
                        # withdrawal_path has length horizon; align by
                        # padding with NaN at year_offset == horizon (no
                        # further withdrawal at the end-of-horizon snapshot).
                        wd_padded = list(withdrawal_path) + [np.nan]

                        chunk = pd.DataFrame({
                            "portfolio": portfolio_code,
                            "fee": fee,
                            "start_year": start_year,
                            "horizon": horizon,
                            "swr_rate": swr,
                            "year_offset": np.arange(n_points, dtype=np.int32),
                            "balance": balance_path,
                            "withdrawal": wd_padded,
                        })
                        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    if verbose:
        print(f"\nTotal trajectory rows: {len(df):,}")
    return df


# =========================================================================
# MACRO CONTEXT TABLE
# =========================================================================

# Default mapping from macro variable name -> (transform, source column).
# Each entry is a (transform, source_column) tuple:
#   ("direct", col) - copy column as-is.
#   ("yoy",    col) - treat source as a level series and derive year-over-year
#                     change as a decimal (e.g. 0.05 = 5%).
# Column name choices reflect master_annual.csv contents documented in
# Data_Legend_v4.md. The `yoy` transform is required for several JST and
# aggregated columns where the underlying series is a level (CPI level, real
# GDP per capita level) and the analytical use needs a rate of change.
# Bare strings still accepted for backward compatibility (treated as direct).
DEFAULT_MACRO_COLUMN_MAP = {
    # --- Direct (use as-is) ---
    "us_cape": ("direct", "agg_eoy_Shiller_CAPE"),
    "us_cape_tr": ("direct", "agg_eoy_Shiller_TR CAPE"),
    "us_dividend_yield": ("direct", "jst_us_eq_dp"),
    "us_10y_yield": ("direct", "agg_eoy_Shiller_Rate GS10"),
    "uk_jst_dividend_yield": ("direct", "jst_uk_eq_dp"),
    "uk_jst_eq_capgain": ("direct", "jst_uk_eq_capgain"),
    "uk_jst_bond_rate": ("direct", "jst_uk_ltrate"),
    "uk_jst_bill_rate": ("direct", "jst_uk_stir"),
    "uk_jst_unemployment": ("direct", "jst_uk_unemp"),
    "uk_jst_debt_gdp": ("direct", "jst_uk_debtgdp"),
    "uk_jst_crisis_flag": ("direct", "jst_uk_crisisJST"),
    "uk_10y_yield": ("direct", "agg_eoy_UK_10Y"),
    "uk_10y_yield_alt": ("direct", "agg_eoy_GUKG10"),
    "uk_base_rate": ("direct", "agg_eoy_UKBRBASE"),
    "gbp_usd": ("direct", "agg_eoy_GBP_USD"),
    "gbp_usd_alt": ("direct", "agg_eoy_GBP"),
    # --- Levels: derive YoY (returns decimal, e.g. 0.05 = 5%) ---
    "us_cpi_yoy": ("yoy", "agg_eoy_Shiller_CPI"),
    # Splice column: chained RPI 1948-1986 + Bloomberg UKRPI 1987-2025.
    # The driver notebook is responsible for adding `agg_eoy_UKRPI_spliced`
    # to master_annual before calling build_macro_context. See notebook 09
    # pre-processing cell for splice logic and verification.
    "uk_rpi_yoy": ("yoy", "agg_eoy_UKRPI_spliced"),
    "uk_jst_cpi_yoy": ("yoy", "jst_uk_cpi"),
    "uk_jst_rgdp_pc_growth": ("yoy", "jst_uk_rgdpmad"),
    # --- Levels: kept as level for reference (no transform) ---
    "uk_jst_cpi_level": ("direct", "jst_uk_cpi"),
    "uk_jst_rgdp_pc_level": ("direct", "jst_uk_rgdpmad"),
}


def build_macro_context(master_annual: pd.DataFrame,
                        column_map: Mapping = None,
                        year_col: str = "year") -> pd.DataFrame:
    """
    Build a start-year macro context table for post-hoc quintile
    characterization in Phase 2 / Session 6.

    Each entry in column_map is a (transform, source_column) tuple:
        ("direct", col)  -- copy column as-is.
        ("yoy",    col)  -- treat source as a level series and derive
                            year-over-year change (decimal).

    Bare-string entries are accepted for backward compatibility and treated
    as ("direct", col).

    Engineered columns appended automatically:
        us_real_10y_yield = us_10y_yield/100 - us_cpi_yoy
        uk_real_10y_yield = uk_10y_yield/100 - uk_rpi_yoy
    (Yields are stored in percent format; YoY columns in decimal. The /100
    conversion brings yields to decimal form before subtracting inflation.)

    Parameters
    ----------
    master_annual : DataFrame with a `year` column (or year as index) and
                    the columns referenced in column_map.
    column_map    : dict mapping output variable name -> (transform, source_col)
                    or just source_col string. Defaults to
                    DEFAULT_MACRO_COLUMN_MAP.
    year_col      : name of the year column. Pass None if year is already the
                    index.

    Returns
    -------
    DataFrame indexed by year. Missing source columns produce all-NaN output
    and are reported in print output.
    """
    if column_map is None:
        column_map = DEFAULT_MACRO_COLUMN_MAP

    if year_col is not None and year_col in master_annual.columns:
        df = master_annual.set_index(year_col).copy()
    else:
        df = master_annual.copy()
    df = df.sort_index()

    out = pd.DataFrame(index=df.index)
    missing = []

    for var_name, spec in column_map.items():
        # Backward compatibility: bare-string entries treated as "direct".
        if isinstance(spec, str):
            transform, src_col = "direct", spec
        else:
            transform, src_col = spec

        if src_col not in df.columns:
            out[var_name] = np.nan
            missing.append((var_name, src_col, transform))
            continue

        if transform == "direct":
            out[var_name] = df[src_col]
        elif transform == "yoy":
            # Year-over-year decimal change derived from the level series.
            # fill_method=None: do NOT forward-fill NaN values before
            # computing pct_change. Otherwise trailing NaN years (e.g. JST
            # data ending 2020 against a 1870-2025 master index) silently
            # produce spurious zeros for years 2021-2025. This was the
            # default behavior in older pandas; we set it explicitly so the
            # output is pandas-version-independent.
            level = df[src_col].astype(float)
            out[var_name] = level.pct_change(fill_method=None)
        else:
            raise ValueError(
                f"Unknown transform '{transform}' for {var_name}; "
                "valid: 'direct', 'yoy'."
            )

    if missing:
        print("  Macro columns NOT FOUND (filled NaN):")
        for var_name, col_name, transform in missing:
            print(f"    {var_name:30s} <- ({transform}) {col_name}")

    # Engineered: real yields. Yields are in percent format (per Data Legend
    # v3 / Session 4); YoY columns are decimal. Convert yield to decimal
    # before subtracting inflation.
    if "us_10y_yield" in out.columns and "us_cpi_yoy" in out.columns:
        out["us_real_10y_yield"] = (out["us_10y_yield"] / 100.0) - out["us_cpi_yoy"]
    if "uk_10y_yield" in out.columns and "uk_rpi_yoy" in out.columns:
        out["uk_real_10y_yield"] = (out["uk_10y_yield"] / 100.0) - out["uk_rpi_yoy"]

    out.index.name = "year"
    return out.sort_index()


# =========================================================================
# I/O UTILITIES
# =========================================================================

def load_portfolio_returns_from_csv(filepath: str,
                                    year_col: str = "year",
                                    portfolio_cols: Iterable[str] = ("p1", "p2", "p3", "p4")
                                    ) -> dict:
    """
    Load portfolios_real_annual.csv and return a dict of pandas Series, one
    per portfolio, indexed by year.
    """
    df = pd.read_csv(filepath)
    if year_col in df.columns:
        df = df.set_index(year_col)
    return {p: df[p].dropna() for p in portfolio_cols if p in df.columns}


def save_with_metadata(df: pd.DataFrame,
                       parquet_path: str,
                       metadata: dict) -> None:
    """
    Save a DataFrame to parquet and write a sidecar JSON file with run
    metadata. The sidecar lives alongside the parquet at
    `<parquet_path>.meta.json`. All Phase 2 artifacts use this convention so
    we can always tell which run produced which numbers.
    """
    parquet_path = str(parquet_path)
    df.to_parquet(parquet_path, index=False)

    sidecar_path = parquet_path + ".meta.json"
    full_meta = {
        "engine_version": ENGINE_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "parquet_path": parquet_path,
    }
    full_meta.update(metadata)

    with open(sidecar_path, "w") as f:
        json.dump(full_meta, f, indent=2, default=str)


def save_csv_with_metadata(df: pd.DataFrame,
                           csv_path: str,
                           metadata: dict) -> None:
    """
    CSV variant of save_with_metadata for outputs that should be human-readable
    or Excel-openable (e.g. macro context, summary tables).
    """
    csv_path = str(csv_path)
    df.to_csv(csv_path, index=False)

    sidecar_path = csv_path + ".meta.json"
    full_meta = {
        "engine_version": ENGINE_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "csv_path": csv_path,
    }
    full_meta.update(metadata)

    with open(sidecar_path, "w") as f:
        json.dump(full_meta, f, indent=2, default=str)
