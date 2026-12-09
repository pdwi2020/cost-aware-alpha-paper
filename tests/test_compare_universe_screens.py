"""Old-vs-new Screen 0 comparison counts per window."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from compare_universe_screens import window_changes  # noqa: E402


def test_window_changes_counts_added_and_removed():
    idx = pd.MultiIndex.from_product(
        [["A", "B"], pd.to_datetime(["2021-12-30", "2026-01-05"])], names=["ticker", "date"])
    old = pd.Series([True, False, True, False], index=idx)
    new = pd.Series([True, True, False, True], index=idx)
    w = window_changes(old, new)
    assert w["is_2013_2021"] == {"old_eligible": 2, "new_eligible": 1, "added": 0, "removed": 1}
    assert w["test_2025_08_2026_03"] == {"old_eligible": 0, "new_eligible": 2, "added": 2, "removed": 0}
    assert w["validation_2025"] == {"old_eligible": 0, "new_eligible": 0, "added": 0, "removed": 0}
