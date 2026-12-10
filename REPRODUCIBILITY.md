# Reproducibility Package: CAVAL

This document maps the repository to the standard reproducibility layout
(`data_processing / training / backtesting / evaluation`) requested by reviewers
and records the single source of truth for every result in the manuscript.

Current vintage: **spec v4.0-rineng** (`config/spec_v4.yaml`, which records the
changes from v3): first-valid-close price reconstruction and the intercept-free
Track A target r - beta'f. The v3 definition survives only as a comparison
(`src/features/build_target_variant.py`). The v3 forward-window touch remains the
only pre-committed test; every v4 evaluation of a post-2021 window is
exploratory, and each scoring of a window by `run_holdout.py` is logged in
`results/exploratory_window_log.json`.

## Source of truth

- **Specification:** `config/spec_v3.yaml`, status `FROZEN`, committed as
  `64b9feb`. It fixes the universe, the 30 specified features (27
  cross-sectional + 3 macro interactions), Screen-0 thresholds, the cost model,
  FDR/TA-FDR settings, the evaluation windows and the forward-window rule. The
  older `config/spec.yaml` is the Array-era v2 specification, kept for
  provenance only. Do not run against it.
- **Results manifest:** `results/manifest/manifest.json`. Every current result
  in the manuscript traces to a manifest key. `tools/check_coherence.py --strict`
  fails on any number in a document that is neither in the manifest nor
  allowlisted with its reason (parameters, cited figures, history), and asserts
  the headline FDR counts and the macro bindings directly. A stage that does not
  write to the manifest will have its numbers hand-transcribed, and those
  survive a full re-run silently, so every stage records.
- **Discovery-count tripwire:** `config/expected_fdr_counts.json` pins the
  accepted BH/BHY rejection counts per track (now the v4 counts, from a
  standalone `run_fdr.py` on the rebuilt panel). Unintended drift trips the wire;
  a deliberate change is a one-line edit with a written reason. The chain also
  runs `scripts/check_stage_a_consistency.py`, which asserts only what holds on
  any panel (30 features, BHY <= BH, FDR table equals the recorded selections).
- **Touch log:** `results/forward_touch_log.json` is append-only and
  records every scoring of the forward window, including the void first touch
  and the reason the window was re-scored.
- **Exploratory ledger:** `results/exploratory_window_log.json` is append-only
  and records every v4 evaluation of a window through `run_holdout.py`
  (window, spec version and blob, timestamp, reason). A window that reaches the
  forward holdout cannot run without a stated reason.
- **Processed artefacts:** `data/processed/*.parquet` (per-feature FDR, per-fold
  IC, TA-FDR, selection-path PBO, OOS inference, baselines, sensitivity,
  ablation, Russell 2000, SHAP). These are not committed; the chain regenerates
  them. The exception is the four FDR robustness files the supplementary
  material cites (`fdr_placebo`, `fdr_embargoed`, `fdr_regime`,
  `fdr_embargo_comparison`).

## Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # pandas, numpy, scikit-learn, xgboost,
                                       # lightgbm, statsmodels, mapie, shap, ...
```

Python 3.14.3 on macOS 27.2.1 (Apple M2) for the recorded run; Python 3.10 or
later is sufficient. All inputs are public and free (Yahoo Finance via
`yfinance`, the Kenneth French Data Library, FRED). No API keys or paid data are
required. Exact pinned versions are in the manuscript's computational
environment table.

The formal component needs Lean 4 v4.16.0 with mathlib (`formal/`, built
sorry-free; `#print axioms` reports the standard three only).

## Repository to standard tree

| Standard component | Location in this repo | Contents |
|--------------------|-----------------------|----------|
| `data_processing/` | `src/data/`, `src/features/`, `config/spec_v3.yaml` | daily PIT universe build (`build_daily_pit.py`, `universe_v3.py`), Screen-0 data-integrity filter, 30-feature engineering (Tier-1 classic, Tier-2 crowding/intraday/macro-interactions), delisted-price recovery |
| `training/`        | `src/models/`, `src/calibration/` | 9-fold expanding-window walk-forward model suite (Ridge, Lasso, Logit, RF, XGB, LGBM, ensemble), MLP baseline, split-conformal and adaptive-conformal calibration |
| `backtesting/`     | `src/backtest/`, `src/baselines/` | cost-aware portfolio construction, square-root participation impact, calibrated spread/borrow costs (`cost_calibration.py`), cost scenario grid and ARV, baselines (momentum, reversal, naive ML, buy-and-hold), validation, exploratory and forward windows |
| `evaluation/`      | `src/fdr/`, `src/knockoffs/`, `src/diagnostics/`, `src/figures/`, `tools/` | BH / BHY (`run_fdr.py`, `run_bhy.py`), TA-FDR (`run_ta_fdr.py`), search-adjusted FDR (`run_search_adjusted_fdr.py`), selection-path PBO-CSCV + DSR (`run_pbo_selection_path.py`), placebo/embargo, cost-aware knockoffs, factor-adjusted alpha, figures, table export, coherence gate |
| outputs            | `results/`, `data/processed/`, `paper/` | manifest, touch log, parquet artefacts, manuscript and supplement |

`paper/` is gitignored, and so is `results/` apart from four released files
(the manifest, the research ledger, the touch log and the exploratory log): this
is a code repository, and the manuscript and generated outputs live alongside
it rather than inside it.

## Reproducing the headline results

One command runs everything downstream of the feature panel, in dependency
order, with per-stage freshness guards so a restart skips completed work:

```bash
bash scripts/run_v3_full_chain.sh
```

The chain is checkpointed: each finished stage writes
`results/staging/checkpoints/<stage>.done` (time, panel mtime and size, git HEAD),
and a restart skips a stage only if that marker is newer than the panel and
records the same panel signature. The long stages also keep unit checkpoints
(walk-forward and SHAP folds, selection-path PBO configurations, ML-baseline
tracks), so an interruption loses at most one unit. Control it with:

```bash
bash scripts/chain_ctl.sh start [--from STAGE | --reset]  # nohup, own process group, caffeinate -i
bash scripts/chain_ctl.sh pause      # SIGSTOP the group: freezes in place, loses nothing
bash scripts/chain_ctl.sh resume     # SIGCONT
bash scripts/chain_ctl.sh stop       # graceful: exits after the current stage's checkpoint
bash scripts/chain_ctl.sh kill       # SIGTERM; the next start resumes from checkpoints
bash scripts/chain_ctl.sh status     # state, current stage, completed stages, log tail
```

`--from STAGE` forgets STAGE and everything after it (names in
`scripts/chain_lib.sh`, plus `stage_a`, `stage_b`, `stage_c`); `--reset` forgets
all checkpoints. Time limits count only running seconds, so a pause does not
use them up. The driver calls the three stages, which can also be run individually:

1. **Walk-forward IC** (`src/models/run_walk_forward.py`), then
   **Stage A** (`scripts/run_v3_stage_a.sh`): SHAP, BH FDR, BHY, placebo,
   embargo. Stage A waits on the walk-forward by file freshness, not by process
   name: a `pgrep` wait-loop matches its own command line and hangs forever.
2. **Search-adjusted FDR** (`src/fdr/run_search_adjusted_fdr.py`), run outside
   Stage A because its tripwires are meant to stop the chain.
3. **Stage B** (`scripts/run_v3_stage_b.sh`): TA-FDR, selection-path PBO, cost
   scenarios, signals, backtest, sensitivity grid, baselines.
4. **Stage C** (`scripts/run_v3_stage_c.sh`): ex-mega-cap, regime, ablation, ML
   and MLP baselines, conformal, then `tools/record_battery.py`.
5. **Windows and capacity:** the 2025 validation window, exploratory 2022-2024 and the
   exploratory re-evaluation of the forward window via `src/backtest/run_holdout.py`
   (each logged to the exploratory ledger), AUM sweep, turnover decomposition,
   Russell 2000 cross-universe, adaptive conformal.
   Also in the chain: DSR table, walk-forward PBO, feature anatomy, universe
   funnel, the cap-binding check, and the with-intercept target comparison
   (no retrain).
6. **Recording and rendering:** `tools/record_synthesis.py`,
   `tools/regenerate_numbers.py`, `src/figures/make_figures.py`.

The forward holdout is **not** in the chain. `src/backtest/run_forward_holdout.py`
refuses to run unless the spec blob is committed, and every scoring appends to
`results/forward_touch_log.json`; a repeat scoring requires an explicit
`--reevaluation-reason`.

Approximate wall time for the full chain on an 8 GB M2: 5 to 8 hours, dominated
by the walk-forward and the TA-FDR bootstrap.

## What the run should produce

The manifest is the authority. The verdict-level values of the revised
manuscript are the results table in `README.md`; every other value, with the
stage that wrote it and a UTC timestamp, is in `results/manifest/manifest.json`.
The FDR discovery counts (Track A BH / BHY 7 / 5, Track B 4 / 0) are pinned in
`config/expected_fdr_counts.json`, so a run that drifts from them stops.

## Verification gates

```bash
pytest -q                                   # 504 tests
python3 tools/check_coherence.py --strict --tex path/to/main.tex   # manuscript == manifest
cd formal && lake build                     # Lean, 16 theorems, sorry-free
```

`tools/check_anonymity.py` applies only to the anonymised build used for the
earlier double-blind submissions. The Results in Engineering submission is
single-anonymized and named, so that gate is not part of the current path.

## Release policy

The repository is **public** at `github.com/pdwi2020/cost-aware-alpha-paper`.
A version-tagged, DOI-archived release accompanies acceptance (see the
data-availability statement in the manuscript). Raw 1-minute intraday inputs,
processed parquet artefacts (apart from the four FDR files above) and
copyrighted reference PDFs are excluded from the
repository for size and licensing reasons; all results regenerate from the
public free data sources listed above.
