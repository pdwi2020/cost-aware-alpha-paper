"""Record the full inference key set for every scored window, from saved P&L.

The window stages (run_holdout.py, run_forward_holdout.py) now record HAC p,
Lo t/p, bootstrap CIs and the minimum detectable Sharpe through
``inference_manifest_items``. Re-running them would re-score the locked and
forward windows (spending a touch). The daily net P&L they wrote is on disk,
and ``window_inference`` is deterministic given its seed, so this tool applies
the identical function with the identical seed/B to the saved series. It checks
that the previously recorded bootstrap p-value and HAC t are reproduced and
aborts for that window otherwise.

Run:
    python3 -u tools/backfill_window_inference.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest.oos_inference import (  # noqa: E402
    B_BOOT, inference_manifest_items, mds_ann, window_inference)
from src.universe_paths import proc  # noqa: E402

# (manifest namespace, parquet name, seed, stage)
WINDOWS = [
    ("window.locked_oos_2025.track_a", "holdout_pnl_track_a.parquet", 42, "window"),
    ("window.locked_oos_2025.track_b", "holdout_pnl_track_b.parquet", 42, "window"),
    ("window.exploratory_2022_2024.track_a",
     "holdout_pnl_exploratory_2022_2024_track_a.parquet", 42, "window"),
    ("window.exploratory_2022_2024.track_b",
     "holdout_pnl_exploratory_2022_2024_track_b.parquet", 42, "window"),
    ("forward.track_a", "forward_pnl_track_a.parquet", 20260915, "forward"),
]


def main() -> int:
    for ns, fname, seed, stage in WINDOWS:
        path = proc(ROOT, fname)
        if not Path(path).exists():
            print(f"  skip {ns}: {fname} absent")
            continue
        net = pd.read_parquet(path)["net_pnl"].dropna().to_numpy(dtype=float)
        inf = window_inference(net, B=B_BOOT, seed=seed)
        items = inference_manifest_items(inf)
        for key in ("net_sharpe_boot_p", "net_sharpe_nw_t"):
            old = manifest.get(f"{ns}.{key}")
            if old is not None and abs(old - items[key]) > 5e-4:
                sys.exit(f"{ns}.{key}: recorded {old} != recomputed {items[key]}; "
                         "the saved P&L is not the series that was scored")
        track = ns.split(".")[-1].split("_")[1].upper()
        meta = {"source": fname, "seed": seed, "B": B_BOOT, "T": inf["T"],
                "hac_maxlags_rule": "floor(4*(T/100)^(2/9))",
                "hac_p_reference": "standard normal (statsmodels use_t=False)"}
        for key, value in items.items():
            manifest.record(f"{ns}.{key}", value, stage=stage, track=track, meta=meta)
        print(f"  {ns}: T={inf['T']} nw_t={items['net_sharpe_nw_t']:+.3f} "
              f"nw_p={items['net_sharpe_nw_p']:.4f} boot_p={items['net_sharpe_boot_p']:.4f} "
              f"mds={items['mds_ann']:.3f}")
    # In-sample window: no inference run, but the MDS of a T-day window is a
    # function of T alone (2013-2021 weekly book, 2267 trading days in tab:oos).
    is_days = 2267
    manifest.record("backtest.track_a.is_mds_ann", mds_ann(is_days),
                    stage="backtest", track="A",
                    meta={"T": is_days, "formula": "(z_0.975+z_0.80)*sqrt(252/T)"})
    print(f"  IS: T={is_days} mds={mds_ann(is_days):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
