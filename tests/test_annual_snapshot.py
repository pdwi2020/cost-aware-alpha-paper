"""Tests for the annual-snapshot comparison in src/data/build_daily_pit.py."""

import pandas as pd

from src.data.build_daily_pit import _membership_spelling, annual_lookahead, load_ticker_renames


def test_class_share_spelling_matches_membership():
    assert _membership_spelling({"BRK.B", "BF.B", "AAPL"}) == {"BRK-B", "BF-B", "AAPL"}


def test_lookahead_separates_renamed_members_from_new_firms():
    members = {"AAPL", "FI", "BRK-B", "WBA"}
    snapshot = _membership_spelling({"AAPL", "FISV", "BRK.B", "APP"})
    out = annual_lookahead(snapshot, members, {"FISV": "FI"})
    assert out["snapshot_symbols_not_members"] == ["APP", "FISV"]
    assert out["renamed_members"] == {"FISV": "FI"}
    assert out["firms_not_members"] == ["APP"]
    # FI is in the snapshot as FISV, so only WBA left before the snapshot.
    assert out["members_not_in_snapshot"] == ["WBA"]


def test_rename_counts_only_if_the_old_symbol_was_a_member():
    out = annual_lookahead({"PSKY"}, {"AAPL"}, {"PSKY": "PARA"})
    assert out["renamed_members"] == {}
    assert out["firms_not_members"] == ["PSKY"]


def test_load_ticker_renames(tmp_path):
    path = tmp_path / "renames.csv"
    pd.DataFrame({"old_symbol": ["MMC"], "new_symbol": ["MRSH"], "effective": ["2026-01-14"],
                  "company": ["Marsh"], "evidence": ["x"]}).to_csv(path, index=False)
    assert load_ticker_renames(path) == {"MRSH": "MMC"}
    assert load_ticker_renames(tmp_path / "missing.csv") == {}
