"""tests/test_exploratory_ledger.py: exploratory window evaluations are disclosed, never confirmatory.

    python3 -m pytest tests/test_exploratory_ledger.py -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest import exploratory_ledger as el  # noqa: E402


@pytest.fixture()
def spec(tmp_path):
    p = tmp_path / "spec_v4.yaml"
    p.write_text('meta:\n  spec_version: "4.0-rineng"\n')
    return p


def test_entries_are_appended_never_replaced(tmp_path, spec):
    ledger = tmp_path / "log.json"
    el.append_entry("2025-08-01", "2026-03-31", "a", "first", ledger=ledger, spec=spec)
    first = json.loads(ledger.read_text())[0]
    el.append_entry("2022-01-01", "2024-12-31", "b", "second", ledger=ledger, spec=spec)
    entries = json.loads(ledger.read_text())
    assert len(entries) == 2 and entries[0] == first
    assert entries[1]["window"] == "2022-01-01..2024-12-31"


def test_entry_records_window_version_blob_time_reason(tmp_path, spec):
    e = el.append_entry("2025-08-01", "2026-03-31", "lbl", "why", ledger=tmp_path / "l.json", spec=spec)
    assert e["window"] == "2025-08-01..2026-03-31"
    assert e["spec_version"] == "4.0-rineng"
    assert len(e["spec_blob"]) == 40 and e["scored_at_utc"] and e["reason"] == "why"
    assert e["confirmatory"] is False


def test_blob_hash_matches_git(tmp_path):
    import subprocess
    f = tmp_path / "x.txt"
    f.write_text("hello\n")
    expected = subprocess.run(["git", "hash-object", str(f)], capture_output=True, text=True).stdout.strip()
    assert el.git_blob_hash(f) == expected


def test_blank_reason_is_rejected(tmp_path, spec):
    with pytest.raises(ValueError):
        el.append_entry("2025-08-01", "2026-03-31", "l", "   ", ledger=tmp_path / "l.json", spec=spec)


def test_forward_window_detection():
    assert el.touches_forward_window("2026-03-31")
    assert el.touches_forward_window("2025-08-01")
    assert not el.touches_forward_window("2025-07-31")


def test_run_holdout_refuses_forward_window_without_a_reason():
    from src.backtest import run_holdout
    with pytest.raises(SystemExit, match="REFUSED"):
        run_holdout.main(["--start", "2025-08-01", "--end", "2026-03-31", "--label", "x"])

