"""FDR on Track A with the intercept-free target (R1 point 7b).

Same estimand and machinery as ``run_fdr.py`` (daily cross-sectional Spearman IC
over Screen-0 eligible names in the 2013-2021 walk-forward windows, stationary
block bootstrap with the stage's block length / draws / seed, BH and BHY at
q = 0.10 over the same 30-feature family), but the target is
``target_track_a_no_intercept`` = r - beta'f (see
``src/features/build_target_no_intercept.py``).

Outputs
-------
    data/processed/daily_ic_track_a_no_intercept.parquet
    data/processed/fdr_no_intercept.parquet     per-feature table (both targets)
    manifest keys  fdr_no_intercept.track_a.*

Run:  python3 -u src/fdr/run_fdr_no_intercept.py      (about 3-4 minutes)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest
from src.data.lean_load import load_features_lean
from src.features.build_target_no_intercept import COL, OUT as TARGET_PATH
from src.features.feature_spec import feature_columns
from src.fdr import daily_ic
from src.fdr.run_fdr import (
    BLOCK_LENGTH_DAYS, BOOTSTRAP_SEED, FDR_Q, N_BOOTSTRAP,
    run_bh_bhy_on_boot_stats, stationary_bootstrap_pvalue,
)

TRACK = "track_a"
OUT_TABLE = ROOT / "data" / "processed" / "fdr_no_intercept.parquet"
FDR_PATH = ROOT / "data" / "processed" / "fdr_results.parquet"
NS = "fdr_no_intercept.track_a"


def log(msg: str) -> None:
    print(msg, flush=True)


def load_panel() -> pd.DataFrame:
    df = load_features_lean(ROOT / "data" / "processed" / "features_all.parquet")
    df.index = df.index.set_levels([df.index.levels[0], pd.to_datetime(df.index.levels[1])])
    tgt = pd.read_parquet(TARGET_PATH)[COL].astype("float32")
    df[COL] = tgt.reindex(df.index)
    return df


def main() -> pd.DataFrame:
    t0 = time.time()
    log("=== FDR with the intercept-free Track A target ===")
    df = load_panel()
    features = feature_columns(df)
    ic = daily_ic.load_or_compute("track_a_no_intercept", lambda: df, features, COL)
    log(f"  daily IC matrix {ic.shape}  ({time.time() - t0:.0f}s)")

    stats = {f: stationary_bootstrap_pvalue(ic[f], block_len=BLOCK_LENGTH_DAYS,
                                            n=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)
             for f in features}
    res = run_bh_bhy_on_boot_stats(stats, track=TRACK, q=FDR_Q)

    main_res = pd.read_parquet(FDR_PATH)
    main_res = main_res.loc[main_res["track"] == TRACK].set_index("feature")
    res = res.set_index("feature")
    res = res.join(main_res[["ic_bar", "t_stat", "boot_p", "bh_rejected", "bhy_rejected"]],
                   rsuffix="_deployed")
    res = res.rename(columns={"ic_bar": "ic_bar_no_intercept", "t_stat": "t_stat_no_intercept",
                              "boot_p": "boot_p_no_intercept",
                              "bh_rejected": "bh_rejected_no_intercept",
                              "bhy_rejected": "bhy_rejected_no_intercept"})
    res["sign_flip"] = np.sign(res["ic_bar_no_intercept"]) != np.sign(res["ic_bar_deployed"])
    res.reset_index().to_parquet(OUT_TABLE, index=False)

    n_bh = int(res["bh_rejected_no_intercept"].sum())
    n_bhy = int(res["bhy_rejected_no_intercept"].sum())
    n_bh0 = int(res["bh_rejected_deployed"].sum())
    n_bhy0 = int(res["bhy_rejected_deployed"].sum())
    log(f"\n  BH  rejected: {n_bh}/30 (deployed target {n_bh0})")
    log(f"  BHY rejected: {n_bhy}/30 (deployed target {n_bhy0})")
    show = res[["ic_bar_deployed", "ic_bar_no_intercept", "boot_p_no_intercept",
                "bh_rejected_deployed", "bh_rejected_no_intercept"]].round(4)
    log(show.sort_values("ic_bar_no_intercept").to_string())

    meta = {"estimand": "daily_cross_sectional_spearman_ic", "target": COL,
            "block_len": BLOCK_LENGTH_DAYS, "n_samples": N_BOOTSTRAP, "q": FDR_Q,
            "source": "src/fdr/run_fdr_no_intercept.py"}
    manifest.record(f"{NS}.n_selected_bh", n_bh, stage="fdr", track="A", meta=meta)
    manifest.record(f"{NS}.n_selected_bhy", n_bhy, stage="fdr", track="A", meta=meta)
    manifest.record(f"{NS}.selected_features_bh",
                    sorted(res.index[res["bh_rejected_no_intercept"]]), stage="fdr", track="A")
    manifest.record(f"{NS}.selected_features_bhy",
                    sorted(res.index[res["bhy_rejected_no_intercept"]]), stage="fdr", track="A")
    manifest.record(f"{NS}.n_sign_flips", int(res["sign_flip"].sum()), stage="fdr", track="A")
    manifest.record(f"{NS}.n_selected_bh_deployed_target", n_bh0, stage="fdr", track="A",
                    meta={"source": "fdr_results.parquet, same run"})
    manifest.record(f"{NS}.n_selected_bhy_deployed_target", n_bhy0, stage="fdr", track="A")
    for f in features:
        manifest.record(f"{NS}.feature.{f}",
                        {"ic_bar": float(res.loc[f, "ic_bar_no_intercept"]),
                         "ic_bar_deployed": float(res.loc[f, "ic_bar_deployed"]),
                         "boot_p": float(res.loc[f, "boot_p_no_intercept"]),
                         "ci_low": float(res.loc[f, "ci_low"]),
                         "ci_high": float(res.loc[f, "ci_high"]),
                         "n_days": int(res.loc[f, "n_days"])},
                        stage="fdr", track="A")
    manifest.record(f"{NS}.ret_252d.ic_bar", float(res.loc["ret_252d", "ic_bar_no_intercept"]),
                    stage="fdr", track="A")
    manifest.record(f"{NS}.ret_252d.ic_bar_deployed_target",
                    float(res.loc["ret_252d", "ic_bar_deployed"]), stage="fdr", track="A")
    log(f"\nTotal {time.time() - t0:.0f}s")
    return res


if __name__ == "__main__":
    main()
