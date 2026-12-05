"""Internal-consistency gate after Stage A (no hard-coded counts).

BH/BHY counts change by design when the panel or the target changes, so this
asserts only what must hold on any panel: the FDR table is complete (30 features
per track), BHY never rejects more than BH, every BHY rejection is also a BH
rejection, no rejection rests on a missing p-value, and the FDR table agrees
with the selections that run_fdr.py recorded in the manifest in the same run.

Exit 0 when consistent, 1 with the reason otherwise.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402

FAMILY_SIZE = 30
PROBLEMS: list[str] = []

fdr = pd.read_parquet(ROOT / "data" / "processed" / "fdr_results.parquet")
for track in ("track_a", "track_b"):
    g = fdr.loc[fdr["track"] == track]
    n_bh, n_bhy = int(g["bh_rejected"].sum()), int(g["bhy_rejected"].sum())
    print(f"{track}: {len(g)} features, BH {n_bh}, BHY {n_bhy}")
    if len(g) != FAMILY_SIZE:
        PROBLEMS.append(f"{track}: {len(g)} features, expected {FAMILY_SIZE}")
    if n_bhy > n_bh:
        PROBLEMS.append(f"{track}: BHY rejects {n_bhy} > BH {n_bh}")
    if (g["bhy_rejected"] & ~g["bh_rejected"]).any():
        PROBLEMS.append(f"{track}: a BHY rejection is not a BH rejection")
    if (g["bh_rejected"] & g["boot_p"].isna()).any():
        PROBLEMS.append(f"{track}: a rejection rests on a NaN p-value")
    for method in ("bh", "bhy"):
        key = f"fdr.{track}.selected_features_{method}"
        recorded = manifest.get(key)
        if recorded is None:
            PROBLEMS.append(f"manifest key {key} missing")
        elif sorted(recorded) != sorted(g.loc[g[f"{method}_rejected"], "feature"]):
            PROBLEMS.append(f"{track} {method.upper()}: manifest selection differs from fdr_results.parquet")

if PROBLEMS:
    print("INCONSISTENT:\n  " + "\n  ".join(PROBLEMS))
    sys.exit(1)
print("Stage A outputs are internally consistent")
