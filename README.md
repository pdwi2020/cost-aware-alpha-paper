# CAVAL: A Cost-Aware Validation System for Tradable-Alpha Discovery with False Discovery Rate Control

Code, configuration, frozen specification, research ledger and results manifest
for the CAVAL paper (Dwivedi and Lakshmanan, under review). Every current result
in the manuscript is generated from `results/manifest/manifest.json`, which this
repository releases. The version that produced the revised manuscript is tagged
`v2026.12.14`.

The manuscript itself is not in this repository.

## What CAVAL does

CAVAL admits a long-short equity signal only if it clears a data-integrity
screen and four validation screens, with the specification fixed in advance.

| Screen | Question | Test |
|---|---|---|
| 0 | Is the signal measured on a tradeable universe? | Daily point-in-time S&P 500 membership; lagged $5 price and $1M ADV floors; daily returns clipped at ±50% |
| 1 | Is it statistically real? | BH and BHY (Benjamini-Yekutieli) false-discovery-rate control on daily cross-sectional Spearman ICs, stationary-block-bootstrap p-values |
| 2 | Is it tradable? | TA-FDR: BH on net-of-cost P&L, with a joint stationary block bootstrap as the null |
| 3 | Is it robust to costs? | Alpha Robustness Volume over a 60-point cost grid (5 half-spreads, 4 impact coefficients, 3 rebalancing frequencies), and costs estimated from the data (Abdi-Ranaldo and Corwin-Schultz spreads, tiered borrow fees) |
| 4 | Does it hold out of sample? | Re-used validation windows (2022-2024, Jan-Jul 2025) and one pre-committed test window scored under the frozen specification; CSCV-PBO and the Deflated Sharpe Ratio |

Two targets are tested separately and never merged: **Track A**, the five-day
return net of FF5+UMD factor exposure (intercept-free, betas estimated out of
window), and **Track B**, the raw five-day return.

## Results at `v2026.12.14`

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
| Pre-committed test window net Sharpe (Newey-West p) | -0.204 (0.856) |
| PBO, selection estimated on earlier data only | 0.544 |
| Deflated Sharpe Ratio, N = 54 trials | 0.006 |

The manifest holds every other reported value, each with the pipeline stage
that wrote it and a UTC timestamp. Keys under `window.locked_oos_2025` hold the
2025 validation window (January-July); the name is kept from earlier versions,
which treated that window as a holdout. The test window is under `forward`.

## Released artefacts

- `results/manifest/manifest.json`: every reported number, with stage, timestamp
  and specification hash.
- `results/search_ledger.csv`: the research ledger of every hypothesis family and configuration tried.
- `results/exploratory_window_log.json`: the append-only log of every scoring of
  a post-2021 window (2022-2024, 2025 and the test window) by
  `src/backtest/run_holdout.py` under spec v4; none is confirmatory. Other
  stages that run v4 books on post-2021 dates (the ablation, the walk-forward
  strategy study) are exploratory too but are not logged there. The header of
  `config/spec_v4.yaml` says every v4 evaluation is; that file is left as it is
  because the latest log entries record its hash.
- `results/forward_touch_log.json`: the append-only log of test-window scorings.
  It records two touches of the same window under the same specification: the
  first was void (four features were undefined in its panel), and the second,
  re-scored with a written reason, is the logged result. The paper discloses both.
- `config/spec_v3.yaml`: the frozen specification. `src/backtest/run_forward_holdout.py`
  refuses to score the test window unless the file's git blob hash matches the one
  committed. `config/spec_v4.yaml` lists every later change with its reason.

## Data

All inputs are public and free:

- daily prices and volumes from `yfinance`;
- for former constituents that `yfinance` no longer serves, the 1-minute US equity
  bar archive `mito0o852/OHLCV-1m` (Hugging Face), aggregated to regular-hours daily
  bars (`src/data/recover_delisted_prices.py`);
- daily S&P 500 membership from `fja05680/sp500` (MIT licence, pinned commit),
  built by `src/data/build_daily_pit.py`;
- Fama-French five factors and momentum from the Kenneth French Data Library;
- six FRED series: VIX (VIXCLS), the 10Y-2Y term spread (T10Y2Y), the 10-year
  Treasury yield (DGS10), the federal funds rate (DFF), the trade-weighted dollar
  (DTWEXBGS) and WTI crude oil (DCOILWTICO).

Raw and processed data (`data/`, `datasets/`) are not committed, apart from the
four FDR robustness files in `data/processed/` that the supplementary material
cites (`fdr_placebo`, `fdr_embargoed`, `fdr_regime`, `fdr_embargo_comparison`).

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
configs/       model and backtest settings read by the pipeline (fdr.yaml is legacy)
src/data/      universe, membership, price panel, recovery and validation
src/features/  feature panel and Screen 0 eligibility
src/models/    walk-forward models (Ridge, Lasso, logistic, RF, XGBoost, LightGBM, MLP)
src/fdr/       BH/BHY, PBO-CSCV, Deflated Sharpe Ratio
src/backtest/  books, cost model, TA-FDR, robustness, out-of-sample windows
src/knockoffs/ the knockoff extension the supplementary material reports as abandoned
src/calibration/, src/diagnostics/, src/baselines/, src/figures/
tools/         manifest recorders, table generators, coherence and ship checks
scripts/       the chain and the kit builder
tests/         pytest suite
results/       released manifest, research ledger, touch log and exploratory log
figures/       the manuscript's figures, as generated
formal/        Lean 4 proofs of the protocol's core guarantees
archive/       superseded working notes of earlier versions (see archive/README.md)
```

## Citation

```bibtex
@misc{dwivedi2026caval,
  author = {Dwivedi, Paritosh and Lakshmanan, Ramanathan},
  title  = {{CAVAL}: A Cost-Aware Validation System for Tradable-Alpha
            Discovery with False Discovery Rate Control},
  year   = {2026},
  note   = {Manuscript under review. Code: https://github.com/pdwi2020/cost-aware-alpha-paper, tag v2026.12.14}
}
```

## License

MIT; see `LICENSE`.
