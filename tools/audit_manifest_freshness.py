#!/usr/bin/env python3
"""List manifest entries older than a run, and whether anything still reads them.

A stage that does not write to the manifest leaves its previous value in place,
and a full re-run then looks complete while the paper quotes a number from an
older panel or spec. This audit compares every entry's timestamp (UTC) with the
start of the run and, for each stale entry, reports who still consumes it:

    macro   its generated LaTeX macro is used in a manuscript source file
    code    the literal key appears in a Python file under src/ or tools/
            (table generators and recorders read keys by name)

Stale entries that nothing consumes are listed separately: they are harmless
but are candidates for removal.

Usage:
    python3 tools/audit_manifest_freshness.py --since 2026-12-05T19:30:00Z
    python3 tools/audit_manifest_freshness.py --since ... --fail-on-consumed
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from regenerate_numbers import sanitise_key  # noqa: E402

MANIFEST = ROOT / "results" / "manifest" / "manifest.json"
GENERATED = {"generated_numbers.tex"}


def parse_utc(text: str) -> datetime:
    ts = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def manuscript_text() -> str:
    paper = ROOT / "paper"
    files = [p for p in paper.glob("*.tex") if p.name not in GENERATED]
    return "\n".join(p.read_text(errors="replace") for p in files)


def code_text() -> str:
    files = [*ROOT.glob("src/**/*.py"), *ROOT.glob("tools/*.py")]
    me = Path(__file__).resolve()
    return "\n".join(p.read_text(errors="replace") for p in files if p.resolve() != me)


def audit(entries: dict, since: datetime, tex: str, code: str) -> dict:
    stale = {}
    for key, e in entries.items():
        ts = e.get("timestamp") if isinstance(e, dict) else None
        if ts is None or parse_utc(ts) < since:
            macro = sanitise_key(key)
            uses = []
            if f"\\{macro}" in tex:
                uses.append("macro")
            if f'"{key}"' in code or f"'{key}'" in code:
                uses.append("code")
            stale[key] = {"timestamp": ts, "uses": uses, "macro": macro}
    return stale


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", required=True, help="run start, ISO 8601 (UTC if no offset)")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--fail-on-consumed", action="store_true",
                    help="exit 1 if any stale entry is still consumed")
    args = ap.parse_args(argv)

    entries = json.loads(args.manifest.read_text())
    since = parse_utc(args.since)
    stale = audit(entries, since, manuscript_text(), code_text())
    consumed = {k: v for k, v in stale.items() if v["uses"]}
    unused = sorted(k for k, v in stale.items() if not v["uses"])

    print(f"{len(entries)} entries; {len(entries) - len(stale)} written since {since.isoformat()}; "
          f"{len(stale)} older ({len(consumed)} still consumed, {len(unused)} unused)\n")
    print("STALE AND CONSUMED")
    for k in sorted(consumed):
        v = consumed[k]
        print(f"  {k:70s} {str(v['timestamp'])[:19]}  {'+'.join(v['uses'])}")
    by_ns = defaultdict(int)
    for k in unused:
        by_ns[k.split(".")[0]] += 1
    print("\nSTALE, UNUSED (by namespace): "
          + ", ".join(f"{ns} {n}" for ns, n in sorted(by_ns.items())))
    return 1 if (args.fail_on_consumed and consumed) else 0


if __name__ == "__main__":
    sys.exit(main())
