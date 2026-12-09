"""The panel-universe gate fails on an annual-snapshot screen and passes on a daily one."""

import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "check_panel_universe", Path(__file__).resolve().parent.parent / "scripts" / "check_panel_universe.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

DATES = pd.bdate_range("2025-12-01", "2026-01-30")
NAMES = [f"T{i:02d}" for i in range(20)]
MEMBERSHIP = pd.DataFrame([(t, d) for t in NAMES for d in DATES], columns=["ticker", "date"])


def panel(eligible):
    return pd.DataFrame([(t, d, eligible(t, d)) for t in NAMES + ["OUT"] for d in DATES],
                        columns=["ticker", "date", "s0_eligible"])


def test_daily_screen_passes():
    report = gate.universe_report(panel(lambda t, d: t != "OUT"), MEMBERSHIP)
    assert gate.failures(report) == []


def test_annual_screen_without_2026_snapshot_fails():
    report = gate.universe_report(panel(lambda t, d: t != "OUT" and d.year == 2025), MEMBERSHIP)
    bad = gate.failures(report)
    assert any("2026" in b and "no eligible name" in b for b in bad)
    assert any("2026" in b and "member-days eligible" in b for b in bad)


def test_non_members_admitted_fail():
    report = gate.universe_report(panel(lambda t, d: True), MEMBERSHIP)
    assert any("not members" in b for b in gate.failures(report))
