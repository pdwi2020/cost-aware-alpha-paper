"""What the switch from the annual-snapshot screen to daily membership changed.

Compares Screen 0 eligibility of the panel built before 2026-12-09 (annual
snapshots, archived on X9) with the current panel (daily membership), on the
same (ticker, date) rows, for each evaluation window. Writes
results/universe_screen_fix.json and manifest keys universe.screen_fix.*,
which the manuscript and the response letter quote.

Run once after the rebuild (needs the archived panel, so X9 must be mounted):
    python3 -u tools/compare_universe_screens.py [--old PATH] [--new PATH]
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import manifest  # noqa: E402

OLD = Path("/Volumes/Crucial X9/Research Projects/ML_Paper/archive/"
           "panel_annual_screen0_20261209/features_all.parquet")
NEW = ROOT / "data" / "processed" / "features_all.parquet"
MEMBERSHIP = ROOT / "datasets" / "sp500_daily_pit" / "membership_daily.parquet"
OUT = ROOT / "results" / "universe_screen_fix.json"

WINDOWS = {
    "is_2013_2021": ("2013-01-01", "2021-12-31"),
    "validation_2022_2024": ("2022-01-01", "2024-12-31"),
    "validation_2025": ("2025-01-01", "2025-07-31"),
    "test_2025_08_2026_03": ("2025-08-01", "2026-03-31"),
}


def _gate():
    spec = importlib.util.spec_from_file_location(
        "check_panel_universe", ROOT / "scripts" / "check_panel_universe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eligibility(path: Path) -> pd.Series:
    s = pd.read_parquet(path, columns=["s0_eligible"])["s0_eligible"]
    return s.astype("boolean").fillna(False).astype(bool)


def window_changes(old: pd.Series, new: pd.Series) -> dict:
    """Eligible stock-days per window before and after, and the two differences."""
    both = pd.concat({"old": old, "new": new}, axis=1, join="inner")
    dates = both.index.get_level_values("date")
    out = {}
    for name, (lo, hi) in WINDOWS.items():
        w = both[(dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi))]
        o, n = w["old"], w["new"]
        out[name] = {"old_eligible": int(o.sum()), "new_eligible": int(n.sum()),
                     "added": int((n & ~o).sum()), "removed": int((o & ~n).sum())}
    return out


def screen_coverage(path: Path, years: range) -> dict:
    """Range over years of the member-day share a screen kept and of its non-member share."""
    gate = _gate()
    panel = pd.read_parquet(path, columns=["s0_eligible"]).reset_index()
    report = gate.universe_report(panel, pd.read_parquet(MEMBERSHIP, columns=["ticker", "date"]))
    r = report.loc[[y for y in years if y in report.index]]
    return {"coverage_min": float(r["coverage"].min()), "coverage_max": float(r["coverage"].max()),
            "non_member_share_min": float(r["non_member_share"].min()),
            "non_member_share_max": float(r["non_member_share"].max()),
            "years": f"{r.index.min()}-{r.index.max()}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", type=Path, default=OLD)
    ap.add_argument("--new", type=Path, default=NEW)
    args = ap.parse_args()
    if not args.old.exists():
        raise FileNotFoundError(f"{args.old} not found; mount X9 or pass --old")

    result = {"windows": window_changes(eligibility(args.old), eligibility(args.new)),
              "annual_screen_is": screen_coverage(args.old, range(2013, 2022)),
              "daily_screen_is": screen_coverage(args.new, range(2013, 2022)),
              "old_panel": str(args.old), "new_panel": str(args.new)}
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    meta = {"source": OUT.name, "old_panel": "annual-snapshot screen (pre 2026-12-09)"}
    for window, counts in result["windows"].items():
        for name, value in counts.items():
            manifest.record(f"universe.screen_fix.{window}.{name}", value, stage="universe", meta=meta)
    # Whole percentages for the prose ("kept 76-92% of member-days").
    for screen in ("annual", "daily"):
        stats = result[f"{screen}_screen_is"]
        for name, value in stats.items():
            if name != "years":
                manifest.record(f"universe.screen_fix.{screen}_is.{name}_pct", int(round(100 * value)),
                                stage="universe", meta={**meta, "years": stats["years"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
