# Safe Withdrawal Rates for UK Retirees: Replication Package

Code and data for the MiM thesis "Safe Withdrawal Rates for UK Retirees: A Historical Reassessment of the 4% Rule" (Andy Hodge, ESCP Business School, supervisor Prof. Konark Saxena).

**This repository is private.** Data/raw and Data/cleaned contain extracts from licensed sources (Bloomberg terminal exports, FTSE Russell index data, JST Macrohistory R6). It is shared with the thesis supervisor and review board for verification only. Do not redistribute or make public.

## Structure

| Path | Contents |
| :--- | :--- |
| `01_...ipynb` to `20_...ipynb` | The full analysis pipeline, numbered in run order (09b extends the 09 cache) |
| `scripts/` | `swr_engine.py` (simulation engine imported by the notebooks) plus the three standalone scripts behind Table 5.2, Table B.1 and Table B.2 |
| `Data/raw/` | Source extracts as received (Shiller, JST Macrohistory R6, Bloomberg/FTSE exports) |
| `Data/cleaned/` | Assembled master series (`master_annual.csv`, `master_monthly.csv`, RPI series). The notebook pipeline reads from here |
| `Data/derived/` | Every intermediate and final artifact the notebooks produce, with `.meta.json` provenance sidecars |
| `results/` | Direct CSV/JSON outputs of the three `scripts/` runs |
| `figures/` | The 13 figures as they appear in the thesis, produced by `20_thesis_figures.ipynb` |
| `outputs/figures/` | Diagnostic figures produced by the pipeline notebooks |

## How to reproduce

Environment: Python 3.11+, `pip install -r requirements.txt`.

Run the notebooks from the repository root in numerical order (01, 02, ..., 09, 09b, 10, ..., 19). Each writes its outputs into `Data/derived/`. Notebook `20_thesis_figures.ipynb` then rebuilds all 13 thesis figures into `figures/` from `Data/derived/` alone.

The three standalone scripts are run from anywhere:

```
python scripts/v5_estrada_decomposition.py      # Table 5.2 -> results/v5_estrada_results.csv
python scripts/v3_appendix_b_fitted_classifier.py  # Table B.1 and Figure B.1
python scripts/v5_appendix_b_oos_test.py        # Table B.2 -> results/v5_appendix_b_oos_results.*
```

Every stage is also reproducible in isolation, because all inputs at every layer are committed. To verify a single table or figure, consult the reproduction map in Appendix C (Table C.1) of the thesis, locate the producing artifact or script, and re-run only that step.

Randomness is fixed throughout (bootstrap and permutation seeds are set in the notebooks and scripts, e.g. seed 20260512 for the Estrada-style reshuffling), so re-runs reproduce the published numbers exactly.

## Data provenance notes

- `Data/raw/JSTdatasetR6.xlsx` is the Jorda-Schularick-Taylor Macrohistory Database, release 6, from which the long-run UK and US series in `Data/cleaned/` were extracted.
- `Data/raw/shiller_data_202604.csv` and `ie_data.xls` are Robert Shiller's online dataset (April 2026 vintage), read directly by notebook 01.
- The remaining `Data/raw/` workbooks are Bloomberg and FTSE Russell terminal extracts (licensed; the reason this repository stays private).
- Splice points, deflators and all series-construction decisions are documented in Chapter 3 of the thesis and in the `.meta.json` sidecars in `Data/derived/`.
