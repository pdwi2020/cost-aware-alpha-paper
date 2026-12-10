#!/usr/bin/env bash
# chain_lib.sh -- stage checkpoints, clean stop and pause-safe time limits.
# Sourced by run_v3_full_chain.sh and the three run_v3_stage_*.sh scripts.
#
# A stage that succeeds writes results/staging/checkpoints/<stage>.done holding
# the completion time, a signature of the feature panel (mtime and size) and the
# git HEAD. On a restart a stage is skipped only if its marker is newer than the
# panel, records the same panel signature and (when given) is newer than the
# stage's upstream file. A stage with no marker re-runs, resuming from its own
# unit checkpoints where it has them (src/checkpoint.py).

CKPT_DIR="results/staging/checkpoints"
STOP_FILE="results/staging/STOP"
CURRENT_FILE="results/staging/chain.current"
CHAIN_PANEL="${CHAIN_PANEL:-data/processed/features_all.parquet}"
STOP_RC=75        # "stopped cleanly on request": not a failure

# Every leaf stage in dependency order, for --from. Stage-script leaves are listed
# under their stage so that "--from stage_b" clears all of them.
CHAIN_ORDER=(
  panel_universe_check walk_forward_v3
  shap_v3 fdr_v3 bhy_v3 placebo_v3 embargo_v3 stage_a_consistency
  search_adjusted
  with_intercept_target with_intercept_fdr
  ta_fdr_v3_B2000 pbo_selection_path cost_scenarios_v3 signals_v3 backtest_is_v3
  sensitivity_v3 baselines_v3
  ta_fdr_power feature_anatomy online_fdr factor_hedge
  fdr_seed_stability dsr pbo_walk_forward
  excl_megacap_v3 regime_signal_v3 ml_baseline_v3 mlp_baseline_v3
  conformal_v3
  holdout_locked holdout_exploratory holdout_exploratory_forward oos_subperiods
  aum_sweep turnover_decomp r3b_cross_universe aci conformal_gate brier_calibration
  attribution ablation cap_binding
  wf_strategy_opt predictive_metrics lag_study
  universe_funnel price_panel record_synthesis tab_r3 tab_cost_calibrated tab_search_adjusted tab_ta_fdr tab_windows tab_universe_funnel tab_baselines
  tab_rebal supp_tables regenerate_numbers make_figures
)

panel_sig() { stat -f "%m:%z" "$CHAIN_PANEL"; }
git_head() { git rev-parse --short HEAD 2>/dev/null || echo unknown; }

# ckpt_valid <stage> [<upstream file the stage consumes>]
ckpt_valid() {
    local f="$CKPT_DIR/$1.done"
    [ -f "$f" ] && [ "$f" -nt "$CHAIN_PANEL" ] || return 1
    grep -qx "panel_sig=$(panel_sig)" "$f" || return 1
    [ -z "${2:-}" ] || [ "$f" -nt "$2" ]
}

ckpt_write() {
    mkdir -p "$CKPT_DIR"
    printf 'done_at=%s\npanel_sig=%s\ngit_head=%s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$(panel_sig)" "$(git_head)" > "$CKPT_DIR/$1.done"
}

# The unit-checkpoint directory a stage owns, if any (src/checkpoint.py).
unit_dir_of() {
    case "$1" in
        walk_forward_v3)    echo "$CKPT_DIR/walk_forward" ;;
        shap_v3)            echo "$CKPT_DIR/shap" ;;
        pbo_selection_path) echo "$CKPT_DIR/pbo_selection_path" ;;
        lag_study)          echo "$CKPT_DIR/lag_study" ;;
        ml_baseline_v3)     echo "$CKPT_DIR/ml_baseline" ;;
    esac
}

ckpt_clear() {
    rm -f "$CKPT_DIR/$1.done"
    local d; d="$(unit_dir_of "$1")"
    [ -z "$d" ] || rm -rf "$d"
}

# --from <stage|stage_a|stage_b|stage_c>: forget this stage and everything after it.
clear_from() {
    local name="$1" hit=0 s
    case "$name" in stage_a) name=shap_v3 ;; stage_b) name=ta_fdr_v3_B2000 ;;
                    stage_c) name=excl_megacap_v3 ;; esac
    for s in "${CHAIN_ORDER[@]}"; do
        [ "$s" = "$name" ] && hit=1
        [ "$hit" = 1 ] && ckpt_clear "$s"
    done
    [ "$hit" = 1 ] || { echo "unknown stage '$1'; valid: ${CHAIN_ORDER[*]} stage_a stage_b stage_c" >&2; return 1; }
}

clear_all() { rm -rf "$CKPT_DIR"; mkdir -p "$CKPT_DIR"; }

# Between stages: leave cleanly if a STOP file was written by `chain_ctl.sh stop`.
check_stop() {
    if [ -e "$STOP_FILE" ]; then
        say "STOP requested: exiting cleanly before $1 (completed stages are checkpointed)"
        exit "$STOP_RC"
    fi
}

mark_current() { mkdir -p "$(dirname "$CURRENT_FILE")"; echo "$1 since $(date '+%Y-%m-%d %H:%M:%S')" > "$CURRENT_FILE"; }

# run_limited <active-seconds limit> cmd...
# `timeout` measures wall-clock time, so a SIGSTOP pause would eat the budget and
# the command would be killed on resume. This counts only seconds in which the
# watcher itself ran; it is stopped together with the command, so paused time is
# not counted. Returns 124 on timeout, like timeout(1).
run_limited() {
    local limit="$1" active=0 pid rc; shift
    "$@" & pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 2
        active=$((active + 2))
        if [ "$active" -ge "$limit" ] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null; sleep 2; kill -KILL "$pid" 2>/dev/null
            wait "$pid" 2>/dev/null; return 124
        fi
    done
    wait "$pid"; rc=$?
    return "$rc"
}
