"""Daily cross-sectional Spearman IC matrix (date x feature), cached to disk.

A thin wrapper over ``src.fdr.run_fdr.compute_fold_ics`` so that the walk-forward
PBO variant (R1-7a) and the with-intercept-target comparison (R1-7b) estimate the same
estimand as the main FDR stage: the daily rank correlation across Screen-0
eligible names, over the 2013-2021 walk-forward test windows, with the stage's
minimum cross-section size.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.fdr.run_fdr import compute_fold_ics  # noqa: E402
from src.models.model_suite import make_fold_dates  # noqa: E402

PROC = ROOT / "data" / "processed"
FEATURES_PATH = PROC / "features_all.parquet"


def cache_path(tag: str) -> Path:
    return PROC / f"daily_ic_{tag}.parquet"


def compute_daily_ic(df: pd.DataFrame, features: list[str], target_col: str) -> pd.DataFrame:
    """IC matrix (index = date, columns = features) for one target column."""
    daily_all, _, _ = compute_fold_ics(df, features, target_col, make_fold_dates())
    out = pd.DataFrame({f: daily_all[f] for f in features})
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def load_or_compute(tag: str, df_factory, features: list[str], target_col: str,
                    refresh: bool = False, depends_on: tuple[Path, ...] = ()) -> pd.DataFrame:
    """Read ``data/processed/daily_ic_<tag>.parquet`` or build it from ``df_factory()``.

    The cache is rebuilt when it is older than the feature panel or any path in
    ``depends_on`` (e.g. a separately stored target): an existence-only check
    kept serving ICs computed on a superseded panel.
    """
    path = cache_path(tag)
    inputs = (FEATURES_PATH, *depends_on)
    if path.exists() and not refresh and all(path.stat().st_mtime >= p.stat().st_mtime
                                             for p in inputs):
        return pd.read_parquet(path)
    ic = compute_daily_ic(df_factory(), features, target_col)
    ic.to_parquet(path)
    return ic
