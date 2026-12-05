"""Track A target WITHOUT the fitted trailing intercept (R1 point 7b).

The deployed target is the compounded 5-day forward FF5+UMD residual
r - alpha_hat - beta'f, with (alpha_hat, beta) from a trailing 252-day OLS that
ends the day before. Because alpha_hat is the trailing average return left
unexplained by the factors, a stock with a high 252-day return has a high
alpha_hat and so a mechanically LOWER residual: a negative IC for ret_252d /
mom_12_1 is partly built into the target. This script rebuilds the target as
r - beta'f (betas still from the trailing regression WITH an intercept, the
intercept just not subtracted), through the same code path
(``compute_track_a(include_intercept=False)``) and the same sanitised prices.

``--validate`` also rebuilds the deployed target with the flag on and checks it
against ``target_track_a`` in features_all.parquet, so the variant is shown to
differ from the deployed definition only in the one term.

Output (a NEW file; features_all.parquet is not touched):
    data/processed/target_track_a_no_intercept.parquet
        MultiIndex (ticker, date), columns target_track_a_no_intercept

Run:  python3 -u src/features/build_target_no_intercept.py --validate
Expected runtime: about 2-4 minutes per target on this machine.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.features import build_features as bf  # noqa: E402

OUT = ROOT / "data" / "processed" / "target_track_a_no_intercept.parquet"
COL = "target_track_a_no_intercept"


def sanitised_close_wide() -> pd.DataFrame:
    """date x ticker sanitised close, exactly as build_features.main builds it."""
    from src.data import universe_v3

    tickers = universe_v3.pit_tickers(bf.UNIVERSE_START, bf.UNIVERSE_END)
    daily = universe_v3.load_panel(bf.UNIVERSE_START, bf.UNIVERSE_END)
    daily = daily[daily["ticker"].isin(tickers)].reset_index(drop=True)
    daily = bf.sanitize_ohlcv(daily, bf.SANITIZE_CAP)
    close_wide = daily.pivot(index="date", columns="ticker", values="close")
    close_wide.index = pd.to_datetime(close_wide.index)
    return close_wide


def to_long(wide: pd.DataFrame, col: str) -> pd.Series:
    s = wide.stack(future_stack=True).rename(col)
    s.index.names = ["date", "ticker"]
    return s.swaplevel().sort_index()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    db = duckdb.connect(bf.CATALOG, read_only=True)
    factors = bf.load_factors(db)
    close_wide = sanitised_close_wide()

    print("Building the intercept-free target ...")
    variant = bf.compute_track_a(close_wide, factors, include_intercept=False)
    out = to_long(variant, COL).to_frame()
    out.to_parquet(OUT)
    print(f"  saved {OUT.relative_to(ROOT)}  {out.shape}  "
          f"non-NaN {out[COL].notna().mean():.3f}  ({time.time() - t0:.0f}s)")

    if args.validate:
        print("Validating: include_intercept=True against features_all target_track_a ...")
        deployed = to_long(bf.compute_track_a(close_wide, factors, include_intercept=True),
                           "rebuilt")
        stored = pd.read_parquet(bf.OUT_DIR / "features_all.parquet",
                                 columns=["target_track_a"])["target_track_a"]
        j = pd.concat([stored, deployed], axis=1, join="inner").dropna()
        diff = (j["target_track_a"] - j["rebuilt"]).abs()
        print(f"  rows compared {len(j):,}  max|diff| {diff.max():.3e}  "
              f"share exact(1e-6) {(diff < 1e-6).mean():.4f}")
        both = pd.concat([j["rebuilt"], out[COL]], axis=1, join="inner").dropna()
        print(f"  corr(deployed, no-intercept target) = "
              f"{both.corr().iloc[0, 1]:.4f}  "
              f"mean(deployed - no_intercept) = {(both['rebuilt'] - both[COL]).mean():+.2e}")
    print(f"Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
