"""Unit-level checkpoints for long stages, so an interrupted run resumes without losing finished work.

A unit (one walk-forward fold, one backtest configuration, one model track) is
written as a data file plus a ``<key>.ok`` sidecar holding the stamp of the
inputs it was computed from. The sidecar is written last and atomically, so a
unit interrupted mid-write has no sidecar and is simply recomputed. A unit whose
stamp differs from the current inputs (typically the feature panel's mtime) is
stale and is also recomputed, never reused.

Resumed output equals uninterrupted output only if each unit is a pure function
of the stamped inputs. Callers must therefore derive any randomness from the unit
key, not from a generator shared across units.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_ROOT = ROOT / "results" / "staging" / "checkpoints"


def stamp_of(*paths: Path) -> str:
    """Stamp of a set of input files: their modification times in nanoseconds."""
    return "|".join(str(Path(p).stat().st_mtime_ns) for p in paths)


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".ckpt_", suffix=path.suffix)
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Checkpoints:
    def __init__(self, directory: Path, stamp: str):
        self.dir = Path(directory)
        self.stamp = stamp

    def _ok(self, key: str) -> Path:
        return self.dir / f"{key}.ok"

    def _fresh(self, key: str, data: Path) -> bool:
        ok = self._ok(key)
        return data.exists() and ok.exists() and ok.read_text() == self.stamp

    def _commit(self, key: str) -> None:
        _atomic_write(self._ok(key), lambda p: p.write_text(self.stamp))

    def load_json(self, key: str):
        path = self.dir / f"{key}.json"
        return json.loads(path.read_text()) if self._fresh(key, path) else None

    def save_json(self, key: str, obj) -> None:
        # Python's json writes floats with repr, which round-trips exactly.
        _atomic_write(self.dir / f"{key}.json", lambda p: p.write_text(json.dumps(obj)))
        self._commit(key)

    def load_frame(self, key: str) -> pd.DataFrame | None:
        path = self.dir / f"{key}.parquet"
        return pd.read_parquet(path) if self._fresh(key, path) else None

    def save_frame(self, key: str, frame: pd.DataFrame) -> None:
        _atomic_write(self.dir / f"{key}.parquet", lambda p: frame.to_parquet(p))
        self._commit(key)
