"""tests/test_fdr_seed_stability.py: count distribution and admission shares.

    python3 -m pytest tests/test_fdr_seed_stability.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fdr import record_fdr_seed_stability as ss  # noqa: E402


def test_selections_treat_undefined_p_as_one_and_keep_the_family():
    p = pd.Series({"a": 1e-5, "b": np.nan, **{f"n{i}": 0.5 for i in range(28)}})
    bh, bhy = ss.selections(p, q=0.10)
    assert bh["a"] and bhy["a"]
    assert not bh["b"] and not bhy["b"]
    assert int(bh.sum()) == 1 and len(bh) == 30


def test_summary_counts_and_shares():
    rows = []
    for seed, border_in in [(42, True), (43, False), (44, False), (45, True)]:
        rows += [{"seed": seed, "feature": "strong", "p": 1e-4, "bh": True, "bhy": True},
                 {"seed": seed, "feature": "border", "p": 0.003, "bh": True, "bhy": border_in},
                 {"seed": seed, "feature": "null", "p": 0.6, "bh": False, "bhy": False}]
    s = ss.summarise(pd.DataFrame(rows), reported_seed=42, n_boot=20000)
    assert s["n_seeds"] == 4
    assert (s["bh_count_min"], s["bh_count_max"], s["bh_count_reported"]) == (2, 2, 2)
    assert s["bh_count_share_reported"] == 1.0
    assert (s["bhy_count_min"], s["bhy_count_max"], s["bhy_count_reported"]) == (1, 2, 2)
    assert s["bhy_count_share_reported"] == 0.5
    assert s["bhy_count_mode"] == 1               # ties resolve to the smaller count
    assert set(s["features"]) == {"strong", "border"}
    assert s["features"]["border"]["bhy_share"] == 0.5
    assert s["features"]["border"]["p_mc_se"] == pytest.approx(np.sqrt(0.003 * 0.997 / 20000))
