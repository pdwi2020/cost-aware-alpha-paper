"""Does the water-fill position cap bind on the deployed Track A book in sample?

The position rule (main text, Section 5.2) gross-normalises the z-scored
composite and then caps every weight at ``max_single_position``. The cap
rescales the uncapped names on both sides together, so on a day it binds it
could move the long and short books apart. The paper states that the cap never
binds in sample; this stage records the evidence in the manifest.

It replays the deployed pre-cap weights: Screen 0 mask, cross-sectional
z-score, gross normalisation to the exposure target. The z-score's scale
cancels in the normalisation, so these are the simulator's pre-cap weights.
Every signal date is checked, a superset of the weekly rebalancing dates, so a
count of zero holds for the deployed book whatever its rebalancing calendar.

Records:
    positions.track_a.is.max_precap_weight   largest |w| before the cap
    positions.track_a.is.n_dates_cap_binds   dates with largest |w| above the cap
    positions.track_a.is.n_dates             signal dates examined

Run:
    python3 -u src/diagnostics/record_cap_binding.py
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

SIGNALS = ROOT / "data" / "processed" / "signals_track_a.parquet"
FEATURES = ROOT / "data" / "processed" / "features_all.parquet"
CONFIG = ROOT / "configs" / "backtest.yaml"


def precap_weights(signal: pd.DataFrame, eligible: pd.DataFrame,
                   gross: float = 1.0) -> pd.DataFrame:
    """Weights before the cap: masked, z-scored per date, scaled to ``gross``.

    ``signal`` and ``eligible`` are date x ticker; a name missing from
    ``eligible`` on a date is ineligible.
    """
    mask = eligible.reindex(index=signal.index, columns=signal.columns) == True  # noqa: E712
    masked = signal.where(mask)
    z = masked.sub(masked.mean(axis=1), axis=0).div(masked.std(axis=1), axis=0)
    return z.div(z.abs().sum(axis=1), axis=0) * gross


def cap_binding_summary(weights: pd.DataFrame, cap: float) -> dict:
    """Largest pre-cap |w| and the number of dates on which it exceeds ``cap``."""
    largest = weights.abs().max(axis=1).dropna()
    return {"max_precap_weight": float(largest.max()),
            "n_dates_cap_binds": int((largest > cap).sum()),
            "n_dates": int(len(largest))}


def main() -> None:
    from src import manifest

    cfg = yaml.safe_load(CONFIG.read_text())
    cap, gross = float(cfg["max_single_position"]), float(cfg["gross_exposure_target"])

    signal = pd.read_parquet(SIGNALS)
    signal.index = pd.to_datetime(signal.index)
    elig = pd.read_parquet(FEATURES, columns=["s0_eligible"])["s0_eligible"]
    elig = elig.astype(bool).unstack("ticker")
    elig.index = pd.to_datetime(elig.index)

    summary = cap_binding_summary(precap_weights(signal, elig, gross), cap)
    print(f"{summary['n_dates']} dates ({signal.index.min().date()}..{signal.index.max().date()}); "
          f"largest pre-cap |w| {summary['max_precap_weight']:.4f} against cap {cap}; "
          f"cap binds on {summary['n_dates_cap_binds']} dates")
    meta = {"source": "signals_track_a.parquet + s0_eligible", "cap": cap}
    for key, value in summary.items():
        manifest.record(f"positions.track_a.is.{key}", value,
                        stage="cap_binding", track="A", meta=meta)


if __name__ == "__main__":
    main()
