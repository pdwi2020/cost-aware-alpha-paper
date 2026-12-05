"""tests/test_audit_manifest_freshness.py

    python3 -m pytest tests/test_audit_manifest_freshness.py -q
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import audit_manifest_freshness as amf  # noqa: E402


def test_stale_entries_and_their_consumers():
    entries = {
        "fdr.track_a.n_selected_bh": {"value": 5, "timestamp": "2026-12-05T20:53:04+00:00"},
        "oos.track_a.net_sharpe": {"value": 0.1, "timestamp": "2026-09-17T19:39:42+00:00"},
        "pbo.deployed.track_a.pbo": {"value": 0.2, "timestamp": "2026-06-21T09:53:00"},
        "old.unused": {"value": 1, "timestamp": "2026-01-01T00:00:00+00:00"},
        "no.timestamp": {"value": 1},
    }
    tex = r"the net Sharpe is \OosTrackANetSharpe."
    code = 'x = get("pbo.deployed.track_a.pbo")'
    stale = amf.audit(entries, amf.parse_utc("2026-12-05T19:30:00Z"), tex, code)
    assert set(stale) == {"oos.track_a.net_sharpe", "pbo.deployed.track_a.pbo",
                          "old.unused", "no.timestamp"}
    assert stale["oos.track_a.net_sharpe"]["uses"] == ["macro"]
    assert stale["pbo.deployed.track_a.pbo"]["uses"] == ["code"]
    assert stale["old.unused"]["uses"] == []


def test_naive_timestamps_are_read_as_utc():
    assert amf.parse_utc("2026-06-21T09:53:00") == amf.parse_utc("2026-06-21T09:53:00Z")
