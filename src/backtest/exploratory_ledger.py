"""Append-only ledger of exploratory window evaluations (results/exploratory_window_log.json).

Only the v3 forward-window result is a pre-committed test; it lives in
``results/forward_touch_log.json`` and goes through ``run_forward_holdout.py``.
Every later evaluation of a re-built model on any window, the forward window
included, is exploratory and non-confirmatory. The window scorings made by
``run_holdout.py`` are disclosed here instead, so the touch log keeps meaning
"scorings under the pre-committed specification". Other stages that run books
on post-2021 dates (the ablation, the walk-forward strategy study) are
exploratory as well but do not write to this ledger.

Each entry records the window, the spec version and spec blob hash in force,
the UTC timestamp and the reason. Entries are only ever appended.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
LEDGER = ROOT / "results" / "exploratory_window_log.json"
SPEC = ROOT / "config" / "spec_v4.yaml"

# First day of the v3 forward holdout. A window reaching this date must be disclosed.
FORWARD_START = "2025-08-01"


def git_blob_hash(path: Path) -> str:
    """The hash ``git hash-object`` would give the file, without needing git."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_entries(ledger: Path = LEDGER) -> list[dict]:
    return json.loads(ledger.read_text()) if ledger.exists() else []


def append_entry(start: str, end: str, label: str, reason: str,
                 ledger: Path = LEDGER, spec: Path = SPEC) -> dict:
    """Append one entry and return it. ``reason`` must be a non-empty sentence."""
    if not reason.strip():
        raise ValueError("an exploratory evaluation needs a stated reason")
    entry = {
        "window": f"{start}..{end}",
        "label": label,
        "spec_version": yaml.safe_load(spec.read_text())["meta"]["spec_version"],
        "spec_blob": git_blob_hash(spec),
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "confirmatory": False,
        "reason": reason.strip(),
    }
    entries = read_entries(ledger) + [entry]
    ledger.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=ledger.parent, prefix=".exploratory_log_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)
        f.write("\n")
    os.replace(tmp, ledger)
    return entry


def touches_forward_window(end: str) -> bool:
    return end >= FORWARD_START
