"""Record every number of the single-feature case study (Track A).

The case study follows one feature through both screens. By default it is the
track's most significant feature in the FDR stage (smallest bootstrap p, ties
broken by the larger |IC|), chosen by that rule rather than by hand so the
example cannot be picked for its story. Under the intercept-free target the
reviewed version's example, ret_252d, is no longer significant. The chosen
feature is recorded as ``anatomy.<track>.example_feature``.

R1-4d: the case study quotes an IC of -0.119, a 90% bootstrap interval
[-0.129, -0.109] and a "naive t-statistic of -40", and the abstract repeats
t = -40. The interval implies a bootstrap standard error of about 0.006 and a
t of about -20. Both statistics are of the same daily IC series; they differ
because the naive t treats 2267 days as independent while the 21-day block
bootstrap, which is what the interval and the p-value come from, does not.

This stage rebuilds the daily cross-sectional IC series of one feature with
the same code and settings as run_fdr.py and records, as scalar manifest keys
under ``anatomy.<feature>.<track>.``: the mean IC, the naive t, a Newey-West
HAC t, the bootstrap SE and the bootstrap-implied t, the 90% interval, the
BH/BHY-adjusted p-values over the full 30-feature family, and (Track A) the
Screen 2 figures recorded by run_ta_fdr.py.

HAC lag rule: floor(4 * (T / 100) ** (2 / 9)), the same rule as
src/backtest/oos_inference.newey_west (T = 2267 gives 8 lags).

Run:
    python3 -u src/fdr/record_feature_anatomy.py [--feature NAME] [--track track_a]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest.oos_inference import newey_west  # noqa: E402
from src.data.lean_load import load_features_lean  # noqa: E402
from src.fdr import run_fdr  # noqa: E402
from src.fdr.bh_correction import benjamini_hochberg, bhy_procedure  # noqa: E402
from src.models.model_suite import make_fold_dates  # noqa: E402

BPS = 1e4
SCREEN2_FIELDS = (
    ("mean_gross", "gross_bps_per_day", BPS),
    ("mean_cost", "cost_bps_per_day", BPS),
    ("mean_net", "net_bps_per_day", BPS),
    ("ann_net_sharpe", "net_sharpe", 1.0),
    ("p_net", "p_cost_aware", 1.0),
    ("p_gross", "p_cost_blind", 1.0),
    ("p_stud", "p_studentised", 1.0),
)


def anatomy_stats(ic: pd.Series, family_boot_p: dict[str, float], feature: str) -> dict:
    """All IC-side numbers for one feature (pure function, unit-tested)."""
    boot = run_fdr.stationary_bootstrap_pvalue(
        ic, block_len=run_fdr.BLOCK_LENGTH_DAYS, n=run_fdr.N_BOOTSTRAP,
        seed=run_fdr.BOOTSTRAP_SEED)
    vals = ic.dropna().to_numpy(dtype=float)
    nw = newey_west(vals)

    feats = list(family_boot_p)
    p = np.array([family_boot_p[f] for f in feats], dtype=float)
    _, bh_adj = benjamini_hochberg(p, q=run_fdr.FDR_Q)
    _, bhy_adj = bhy_procedure(p, q=run_fdr.FDR_Q)
    i = feats.index(feature)

    return {
        "n_days": boot["n_days"],
        "ic_bar": boot["ic_bar"],
        "ic_sd": float(np.std(vals, ddof=1)),
        "naive_t": boot["t_stat"],
        "hac_t": nw["nw_t"],
        "hac_p": nw["nw_p"],
        "hac_maxlags": nw["nw_maxlags"],
        "boot_se": boot["boot_se"],
        "boot_implied_t": boot["ic_bar"] / boot["boot_se"],
        "boot_ci90_lo": boot["ci_low"],
        "boot_ci90_hi": boot["ci_high"],
        "boot_p": boot["boot_p"],
        "bh_adj_p": float(bh_adj[i]),
        "bhy_adj_p": float(bhy_adj[i]),
        "family_size": len(feats),
    }


def most_significant_feature(results: pd.DataFrame, track: str) -> str:
    """The track's feature with the smallest bootstrap p (ties: larger |IC|)."""
    sub = results[results.track == track]
    if sub.empty:
        raise ValueError(f"no FDR results for {track}")
    ranked = sub.assign(abs_ic=sub["ic_bar"].abs()).sort_values(
        ["boot_p", "abs_ic", "feature"], ascending=[True, False, True])
    return str(ranked["feature"].iloc[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--feature", default=None,
                    help="default: the track's most significant feature in the FDR stage")
    ap.add_argument("--track", default="track_a", choices=["track_a", "track_b"])
    args = ap.parse_args(argv)
    short = args.track.split("_")[1].upper()
    rule = "explicit --feature"
    if args.feature is None:
        args.feature = most_significant_feature(pd.read_parquet(run_fdr.OUT_RESULTS), args.track)
        rule = "smallest bootstrap p in the FDR stage, ties by larger |IC|"
    print(f"case-study feature: {args.feature} ({rule})")
    manifest.record(f"anatomy.{args.track}.example_feature", args.feature,
                    stage="anatomy", track=short, meta={"rule": rule})

    df = load_features_lean(run_fdr.FEATURES_PATH)
    df.index = df.index.set_levels(
        [df.index.levels[0], pd.to_datetime(df.index.levels[1])])
    ic_all, _, _ = run_fdr.compute_fold_ics(
        df, [args.feature], f"target_{args.track}", make_fold_dates())
    ic = ic_all[args.feature]

    # BH/BHY need the whole family's p-values: the saved fdr stage supplies them.
    res = pd.read_parquet(run_fdr.OUT_RESULTS)
    fam = res[res.track == args.track].set_index("feature")["boot_p"].to_dict()
    st = anatomy_stats(ic, fam, args.feature)

    # Cross-check against what the FDR stage recorded for this feature.
    old = manifest.get(f"fdr.{args.track}.feature.{args.feature}")
    if old is not None:
        for mine, theirs in (("ic_bar", "ic_bar"), ("boot_ci90_lo", "ci_low"),
                             ("boot_ci90_hi", "ci_high")):
            if abs(st[mine] - old[theirs]) > 1e-9:
                sys.exit(f"{mine}={st[mine]} does not reproduce fdr stage "
                         f"{theirs}={old[theirs]}; the features file changed")

    ns = f"anatomy.{args.feature}.{args.track}"
    defs = {
        "naive_t": "ic_bar / (sd / sqrt(n_days)); treats days as independent",
        "hac_t": "Newey-West t of mean daily IC, lags floor(4*(T/100)^(2/9))",
        "boot_se": "sd of 1000 stationary-block-bootstrap means, mean block 21 days, seed 42",
        "boot_implied_t": "ic_bar / boot_se",
        "bh_adj_p": "BH-adjusted bootstrap p over the 30-feature family (q = 0.10)",
    }
    for key, value in st.items():
        manifest.record(f"{ns}.{key}", float(value), stage="anatomy", track=short,
                        meta={"definition": defs.get(key, key)})

    rows = manifest.get(f"ta_fdr.{args.track}.per_feature") or []
    s2 = next((r for r in rows if r.get("feature") == args.feature), None)
    if s2 is not None:
        for src_key, name, scale in SCREEN2_FIELDS:
            if s2.get(src_key) is not None:
                manifest.record(f"{ns}.screen2.{name}", float(s2[src_key]) * scale,
                                stage="anatomy", track=short,
                                meta={"source": f"ta_fdr.{args.track}.per_feature.{src_key}"})
    else:
        print(f"  (no Screen 2 record for {args.feature} on {args.track})")

    for k, v in st.items():
        print(f"  {ns}.{k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
