# CAVAL: A Cost-Aware Validation System for Tradable-Alpha Discovery with False Discovery Rate Control

Code, configuration, frozen specification, research ledger and results manifest
for the CAVAL paper (Dwivedi and Lakshmanan, under review). Every number in the
manuscript is generated from `results/manifest/manifest.json`, which this
repository releases. The version that produced the revised manuscript is tagged
`v2026.12.10`.

The manuscript itself is not in this repository.

## What CAVAL does

CAVAL admits a long-short equity signal only if it clears a data-integrity
screen and four validation screens, with the specification fixed in advance.

| Screen | Question | Test |
|---|---|---|
| 0 | Is the signal measured on a tradeable universe? | Daily point-in-time S&P 500 membership; lagged $5 price and $1M ADV floors; daily returns clipped at ±50% |
| 1 | Is it statistically real? | BH and BHY (Benjamini-Yekutieli) false-discovery-rate control on daily cross-sectional Spearman ICs, stationary-block-bootstrap p-values |
| 2 | Is it tradable? | TA-FDR: BH on net-of-cost P&L, with a joint stationary block bootstrap as the null |
| 3 | Is it robust to costs? | Alpha Robustness Volume over estimated spreads (Abdi-Ranaldo, Corwin-Schultz), tiered borrow fees and an impact-coefficient grid |
| 4 | Does it hold out of sample? | Re-used validation windows (2022-2024, Jan-Jul 2025) and one test window scored once under the frozen specification; CSCV-PBO and the Deflated Sharpe Ratio |

Two targets are tested separately and never merged: **Track A**, the five-day
return net of FF5+UMD factor exposure (intercept-free, betas estimated out of
window), and **Track B**, the raw five-day return.

## Results at `v2026.12.10`

Daily point-in-time S&P 500, 2010-2026; in-sample window 2013-2021; weekly
rebalancing, $100M, base costs. The verdict is negative.

| Quantity | Value |
|---|---|
| Survivorship-union panel overstates the point-in-time panel by | 38.23% |
| Track A features significant (BH / BHY, of 30, q = 0.10) | 7 / 5 |
| Track B features significant (BH / BHY, of 30) | 4 / 0 |
| Features passing TA-FDR, either track | 0 of 30 |
| Net Sharpe that TA-FDR detects with 80% power (one planted feature) | +1.193 |
| Track A in-sample net Sharpe (gross) | -0.068 (+0.100) |
| Validation 2022-2024 / Jan-Jul 2025 net Sharpe | -1.007 / -0.653 |
| Single-touch test window net Sharpe (Newey-West p) | -0.204 (0.856) |
| PBO, selection estimated on earlier data only | 0.544 |
| Deflated Sharpe Ratio, N = 54 trials | 0.006 |

The manifest holds every other reported value, each with the pipeline stage
that wrote it and a UTC timestamp.

## Released artefacts

- `results/manifest/manifest.json`: every reported number, with stage, timestamp
  and specification hash.
- `results/search_ledger.csv`: the research ledger of every hypothesis family and configuration tried.
- `results/forward_touch_log.json`: the append-only log of test-window scorings.
  It records two touches of the same window under the same specification; the
  second, and its reason, are disclosed in the paper.
- `config/spec_v3.yaml`: the frozen specification. `src/backtest/run_forward_holdout.py`
  refuses to score the test window unless the file's git blob hash matches the one
  committed. `config/spec_v4.yaml` lists every later change and is used only for
  results reported as exploratory.

## Data

All inputs are public and free:

- daily prices and volumes from `yfinance`;
- for former constituents that `yfinance` no longer serves, the 1-minute US equity
  bar archive `mito0o852/OHLCV-1m` (Hugging Face), aggregated to regular-hours daily
  bars (`src/data/recover_delisted_prices.py`);
- daily S&P 500 membership from `fja05680/sp500` (MIT licence, pinned commit),
  built by `src/data/build_daily_pit.py`;
- Fama-French five factors and momentum from the Kenneth French Data Library;
- VIX, the 10Y-2Y term spread and the trade-weighted dollar from FRED.

Raw and processed data (`data/`, `datasets/`) are not committed.

## Reproducing the results

```bash
pip install -r requirements.txt

# feature panel (after the data builders in src/data/)
python3 -u src/features/build_features.py        # Tier 1 features and targets
python3 -u src/features/build_features_all.py    # full panel with Screen 0 eligibility

# everything downstream, in order, with checkpoints (several hours on a laptop)
bash scripts/run_v3_full_chain.sh                # run or resume
bash scripts/run_v3_full_chain.sh --reset        # from scratch

# the manuscript's numbers, and a check of documents against them
python3 tools/regenerate_numbers.py              # manifest -> LaTeX macros
python3 tools/check_coherence.py --strict --tex path/to/main.tex

python3 -m pytest                                # test suite
```

The chain's last stages write the generated tables and the macro file the
manuscript reads. `scripts/build_submission_kits.sh` builds the submission
package from a manuscript directory and refuses to ship a document that fails
its checks.

## Layout

```
config/        frozen specification (v3), later changes (v4), overrides
src/data/      universe, membership, price panel, recovery and validation
src/features/  feature panel and Screen 0 eligibility
src/models/    walk-forward models (Ridge, Lasso, logistic, RF, XGBoost, LightGBM, MLP)
src/fdr/       BH/BHY, PBO-CSCV, Deflated Sharpe Ratio
src/backtest/  books, cost model, TA-FDR, robustness, out-of-sample windows
src/calibration/, src/diagnostics/, src/baselines/, src/figures/
tools/         manifest recorders, table generators, coherence and ship checks
scripts/       the chain and the kit builder
tests/         pytest suite
```

## Citation

```bibtex
@misc{dwivedi2026caval,
  author = {Dwivedi, Paritosh and Lakshmanan, Ramanathan},
  title  = {{CAVAL}: A Cost-Aware Validation System for Tradable-Alpha
            Discovery with False Discovery Rate Control},
  year   = {2026},
  note   = {Manuscript under review. Code: https://github.com/pdwi2020/cost-aware-alpha-paper, tag v2026.12.10}
}
```

## License

MIT; see `LICENSE`.
