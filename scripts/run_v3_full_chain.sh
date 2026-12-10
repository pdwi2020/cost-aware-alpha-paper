#!/usr/bin/env bash
# run_v3_full_chain.sh -- everything downstream of the feature panel, in order.
#
# Written after a corr_* source fix forced a second full re-run: issuing the
# stages one at a time is error-prone, and the ordering constraints are real
# (Stage A waits on the walk-forward, Stage B consumes Stage A's selections,
# the windows consume Stage B's sensitivity grid).
#
# Assumes data/processed/features_all.parquet is already current (the v4 panel:
# first-valid-close price reconstruction, intercept-free Track A target).
#
# Checkpointed: every finished stage writes results/staging/checkpoints/<stage>.done
# and a restart skips it (see scripts/chain_lib.sh); the long stages also keep
# unit checkpoints (walk-forward folds, SHAP folds, PBO configurations, ML
# baseline tracks). Pause, resume and stop with scripts/chain_ctl.sh.
#
#   bash scripts/run_v3_full_chain.sh                 # run / resume
#   bash scripts/run_v3_full_chain.sh --from STAGE    # force a re-run from STAGE onward
#   bash scripts/run_v3_full_chain.sh --reset         # forget every checkpoint first

set -uo pipefail
cd "$HOME/ML_Paper" || exit 1

LOG_DIR="results/staging"
mkdir -p "$LOG_DIR"
say() { echo "[$(date +%H:%M:%S)] $*"; }
# shellcheck source=scripts/chain_lib.sh
source scripts/chain_lib.sh

PANEL="$CHAIN_PANEL"
[ -f "$PANEL" ] || { say "ABORT: $PANEL missing"; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --reset) clear_all; say "all checkpoints cleared" ;;
        --from)  shift; clear_from "${1:?--from needs a stage}" || exit 2
                 say "checkpoints cleared from $1 onward" ;;
        *) echo "usage: $0 [--reset] [--from STAGE]" >&2; exit 2 ;;
    esac
    shift
done

# step <name> <active-seconds limit> <command...>
# Skipped when its checkpoint is valid; the checkpoint is written only on success.
step() {
    local name="$1" limit="$2"; shift 2
    if ckpt_valid "$name"; then say "skip $name (checkpoint valid)"; return 0; fi
    check_stop "$name"
    mark_current "$name"
    say "=== $name start"
    if ! run_limited "$limit" "$@" > "$LOG_DIR/${name}.log" 2>&1; then
        say "FAIL: $name (see $LOG_DIR/${name}.log)"
        tail -20 "$LOG_DIR/${name}.log"
        exit 1
    fi
    ckpt_write "$name"
    say "=== $name done"
}

# stage_script <label> <script>: a stage script checkpoints its own leaf stages.
stage_script() {
    local label="$1" script="$2" rc
    check_stop "$label"
    say "=== $label start"
    bash "$script" > "$LOG_DIR/${label}_driver.log" 2>&1; rc=$?
    if [ "$rc" -eq "$STOP_RC" ]; then say "STOP: $label paused at a stage boundary"; exit "$STOP_RC"; fi
    if [ "$rc" -ne 0 ]; then
        say "FAIL: $label (rc=$rc)"; tail -20 "$LOG_DIR/${label}_driver.log"; exit 1
    fi
    say "=== $label done"
}

# ---------------------------------------------------------------------------
# 1. Walk-forward, then Stage A (which waits for the walk-forward to exit).
# The IC file's freshness is checked as well as the checkpoint: Stage A's own
# presence check is existence-only, so a leftover from a previous panel would
# pass it silently.
# ---------------------------------------------------------------------------
IC="data/processed/ic_by_fold.parquet"
if [ ! -s "$IC" ] || [ ! "$IC" -nt "$PANEL" ]; then
    rm -f "$IC" "$CKPT_DIR/walk_forward_v3.done"
fi
# Screen 0 must follow daily index membership before any model sees the panel
# (panels before 2026-12-09 used the retired annual snapshots; see spec_v4
# changes_from_v3.screen0_daily_membership).
step panel_universe_check 900 python3 -u scripts/check_panel_universe.py

# Per-fold checkpoints inside the stage keep finished folds across a restart.
step walk_forward_v3 14400 python3 -u src/models/run_walk_forward.py

stage_script stage_a scripts/run_v3_stage_a.sh

# Stage A's counts are expected to change when the panel or the target
# definition changes, so no v3 count is asserted here. What must hold on any
# panel: 30 features per track, BHY never rejects more than BH, and the FDR
# table is the one the manifest recorded. The pinned v4 counts
# (config/expected_fdr_counts.json) are enforced by search_adjusted below,
# which also recomputes BH/BHY from the stored p-values and stops on any
# mismatch.
step stage_a_consistency 300 python3 -u scripts/check_stage_a_consistency.py

step search_adjusted 3600 python3 -u src/fdr/run_search_adjusted_fdr.py

# The v3 (with-intercept) target as a comparison: rebuild it, check that the
# primary target rebuilds to the stored column, and test it. No retraining.
step with_intercept_target 1800 python3 -u src/features/build_target_variant.py --validate
step with_intercept_fdr 1800 python3 -u src/fdr/run_fdr_with_intercept.py

# ---------------------------------------------------------------------------
# 2. Stage B (TA-FDR, PBO, costs, backtests) and Stage C (battery).
# ---------------------------------------------------------------------------
stage_script stage_b scripts/run_v3_stage_b.sh

# Power and controls for the TA-FDR verdict (Reviewer 5, point 3).
step ta_fdr_power 3600 python3 -u src/backtest/run_ta_fdr_power.py
# After TA-FDR: the case study also records the Screen 2 figures from it.
step feature_anatomy 1800 python3 -u src/fdr/record_feature_anatomy.py
# LORD++ over the IC and the TA-FDR p-values (supporting online-FDR check).
step online_fdr 1800 python3 -u src/fdr/run_alpha_investing.py
# Factor exposure and trailing-hedged net Sharpe of the single-feature books
# (worked example; reads the anatomy case-study feature and the power books).
step factor_hedge 1800 python3 -u src/backtest/run_factor_hedged_books.py
step fdr_seed_stability 3600 python3 -u src/fdr/record_fdr_seed_stability.py
# After the selection-path PBO (Stage B): the deflated Sharpe table and the
# walk-forward variant of the PBO.
step dsr 1800 python3 -u src/fdr/run_dsr.py
step pbo_walk_forward 7200 python3 -u src/fdr/run_pbo_selection_path_wf.py

stage_script stage_c scripts/run_v3_stage_c.sh

# ---------------------------------------------------------------------------
# 3. Windows and capacity. run_holdout writes the IS leg too, so it must come
# after the sensitivity grid that Stage B builds.
#
# None of these windows is a confirmatory test of the v4 model. The only
# pre-committed test is the v3 forward touch (results/forward_touch_log.json).
# Every window evaluated here is therefore disclosed in
# results/exploratory_window_log.json, and the forward window is scored by
# run_holdout.py, never by run_forward_holdout.py.
# ---------------------------------------------------------------------------
step holdout_locked 3600 python3 -u src/backtest/run_holdout.py \
    --log-exploratory "Spec v4 model (first-valid-close panel, intercept-free target) re-evaluated on the 2025 window locked under spec v2/v3. Exploratory, non-confirmatory."
step holdout_exploratory 3600 python3 -u src/backtest/run_holdout.py \
    --start 2022-01-01 --end 2024-12-31 --label exploratory_2022_2024 \
    --log-exploratory "Spec v4 model evaluated on the 2022-2024 window, already used for exploratory evaluation under spec v3. Exploratory, non-confirmatory."
step holdout_exploratory_forward 3600 python3 -u src/backtest/run_holdout.py \
    --start 2025-08-01 --end 2026-03-31 --label exploratory_forward_2025_08_2026_03 \
    --log-exploratory "Spec v4 model evaluated on the v3 forward window after the price-reconstruction fix and the switch to the intercept-free target. The window was scored twice under spec v3 (results/forward_touch_log.json), which remains the only pre-committed test. Exploratory, non-confirmatory; not run through run_forward_holdout.py."
# Per-year split of the exploratory 2022-2024 books (Year-by-Year subsection).
step oos_subperiods 600 python3 -u src/backtest/run_oos_subperiods.py
step aum_sweep 3600 python3 -u src/backtest/run_aum_sweep.py
step turnover_decomp 3600 python3 -u src/backtest/run_turnover_decomp.py
step r3b_cross_universe 3600 python3 -u src/backtest/run_r3b_cross_universe.py
step aci 3600 python3 -u src/calibration/run_aci.py
# Conformal risk gate on the 2025 Track B book (Supplementary S1); needs the
# conformal stage (Stage C), the IS base backtest and holdout_locked.
step conformal_gate 900 python3 -u src/backtest/run_conformal_gate.py
step brier_calibration 3600 python3 -u src/calibration/run_brier_calibration.py
# Feature-group attribution of the deployed in-sample book (checks it reproduces it).
step attribution 1800 python3 -u src/backtest/run_oos_attribution.py
# Component ablation (FDR selection x SHAP weighting) of the deployed book, in
# sample and on 2022-2024. Its baseline must reproduce both deployed figures,
# so it runs after run_holdout has written them.
step ablation 1800 python3 -u src/backtest/run_ablation.py
# Evidence for the dollar-neutrality clause of the position rule: the largest
# pre-cap weight of the deployed in-sample book and the dates the cap binds.
step cap_binding 600 python3 -u src/diagnostics/record_cap_binding.py

# Reviewer 3 (Comments 1, 3, 4): walk-forward strategy optimisation, predictive
# metrics on the saved walk-forward predictions, and the explicit-lag study
# (checkpointed per track, inputs and fold).
step wf_strategy_opt 3600 python3 -u src/backtest/run_wf_strategy_opt.py
step predictive_metrics 3600 python3 -u src/models/run_predictive_metrics.py
step lag_study 14400 python3 -u src/models/run_lag_study.py

# ---------------------------------------------------------------------------
# 4. Manifest, tables, macros, figures.
# ---------------------------------------------------------------------------
step universe_funnel 1800 python3 -u src/data/record_universe_funnel.py
# Price-panel provenance and the yfinance-versus-1-minute cross-source check
# (reads the cached ticker-year table; --refresh needs the X9 1-minute store).
step price_panel 600 python3 -u src/data/record_price_panel.py
step record_synthesis 1800 python3 -u tools/record_synthesis.py
# gen_tab_r3 and gen_tab_cost_calibrated also record to the manifest, so they
# run before the other table generators: check_coherence flags any generated
# table older than the manifest.
step tab_r3 300 python3 -u tools/gen_tab_r3.py
step tab_cost_calibrated 300 python3 -u tools/gen_tab_cost_calibrated.py
# The search-adjusted and TA-FDR tables and macros are rendered straight from
# their runs' outputs (both were once left at a previous vintage while the
# JSON or parquet beside them moved on: Table 6 held the superseded v2
# p-values a reviewer had cited). They are rendered here with the other
# tables, after the last stage that writes the manifest.
step tab_search_adjusted 300 python3 -u tools/gen_tab_search_adjusted.py
step tab_ta_fdr 300 python3 -u tools/gen_tab_ta_fdr.py
step tab_windows 300 python3 -u tools/gen_tab_windows.py
step tab_universe_funnel 300 python3 -u tools/gen_tab_universe_funnel.py
step tab_baselines 300 python3 -u tools/gen_tab_baselines.py
step tab_rebal 300 python3 -u tools/gen_tab_rebal.py
# Supplementary per-feature FDR table and per-fold IC matrix (read the FDR
# results and the walk-forward IC file; both sat at June values outside the chain).
step supp_tables 300 python3 -u src/diagnostics/make_supp_tables.py
step regenerate_numbers 600 python3 -u tools/regenerate_numbers.py
step make_figures 3600 python3 -u src/figures/make_figures.py

rm -f "$CURRENT_FILE"
say "=== FULL CHAIN COMPLETE"
say "next: tools/check_coherence.py, then the manuscript sync"
say "the forward holdout was NOT touched; its v3 result stays the only pre-committed test"
