"""tests/test_dsr.py: the single DSR implementation and the printed Table (R1-4c).

The reviewer's complaint was that the printed rows of the DSR table do not follow
from Eq. (6) with the table's own inputs. These tests parse the generated
``paper/tab_dsr.tex`` and rebuild every DSR from the values printed beside it.

    python3 -m pytest tests/test_dsr.py -q
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.fdr.dsr import (  # noqa: E402
    deflated_sharpe, dsr_from_inputs, dsr_table, expected_max_multiplier,
)
from src.fdr.pbo_cscv import deflated_sharpe_ratio  # noqa: E402

TAB = ROOT / "paper" / "tab_dsr.tex"


def _series(mu=0.0004, sd=0.01, T=2000, seed=0):
    return np.random.default_rng(seed).normal(mu, sd, T)


def test_expected_max_is_increasing_in_n():
    vals = [expected_max_multiplier(n) for n in (2, 7, 54, 210, 5000)]
    assert vals == sorted(vals)
    assert expected_max_multiplier(7) == pytest.approx(1.3868, abs=1e-3)


def test_dsr_is_phi_of_printed_ratio():
    out = deflated_sharpe(_series(), 54)
    z = (out["sr_ann"] - out["expected_max_sr_ann"]) / out["se_sr_ann"]
    assert out["dsr"] == pytest.approx(stats.norm.cdf(z), abs=1e-12)


def test_emax_equals_multiplier_times_se():
    out = deflated_sharpe(_series(), 30)
    assert out["expected_max_sr_ann"] == pytest.approx(
        expected_max_multiplier(30) * out["se_sr_ann"], rel=1e-12)


def test_dsr_decreases_with_trial_count():
    rows = dsr_table(_series(), (7, 14, 30, 54, 162, 210))
    d = [r["dsr"] for r in rows]
    assert all(a > b for a, b in zip(d, d[1:]))


def test_degenerate_series_returns_nan():
    assert np.isnan(deflated_sharpe(np.zeros(500), 10)["dsr"])
    assert np.isnan(deflated_sharpe(np.array([0.01, 0.02]), 10)["dsr"])


def test_fold_level_variant_shares_the_formula():
    """pbo_cscv.deflated_sharpe_ratio delegates E[max] and Phi to src.fdr.dsr."""
    sr, n, t, sd = 0.3, 10, 9, 0.2
    e_max = sd * expected_max_multiplier(n)
    se = np.sqrt((1 + 0.5 * sr ** 2) / (t - 1))
    assert deflated_sharpe_ratio(sr, n, t, sd) == pytest.approx(
        dsr_from_inputs(sr, e_max, se), abs=1e-15)


def _printed_rows():
    rows = []
    for line in TAB.read_text().splitlines():
        if not line.rstrip().endswith("\\\\") or "Pass" in line:
            continue
        cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
        if len(cells) != 6:
            continue
        nums = [float(re.sub(r"[^0-9.+\-]", "", c)) for c in cells[:5]]
        rows.append(dict(n=int(nums[0]), sr=nums[1], emax=nums[2], se=nums[3],
                         dsr=nums[4], passed=cells[5].startswith("Yes")))
    return rows


@pytest.mark.skipif(not TAB.exists(), reason="run src/fdr/run_dsr.py first")
class TestPrintedTable:

    def test_has_every_required_n(self):
        assert [r["n"] for r in _printed_rows()] == [7, 14, 30, 54, 162, 210]

    def test_each_printed_dsr_rebuilds_from_printed_inputs(self):
        for r in _printed_rows():
            rebuilt = dsr_from_inputs(r["sr"], r["emax"], r["se"])
            assert round(rebuilt, 3) == pytest.approx(r["dsr"], abs=1.5e-3), r["n"]

    def test_pass_column_follows_the_threshold(self):
        for r in _printed_rows():
            assert r["passed"] == (r["dsr"] >= 0.95)

    def test_sr_and_se_are_constant_across_rows(self):
        rows = _printed_rows()
        assert len({r["sr"] for r in rows}) == 1
        assert len({r["se"] for r in rows}) == 1

    def test_matches_manifest(self):
        import src.manifest as manifest
        for r in _printed_rows():
            m = manifest.get(f"dsr_table.track_a.n{r['n']}.dsr")
            if m is None:
                pytest.skip("manifest has no dsr_table entries")
            assert round(m, 3) == pytest.approx(r["dsr"], abs=1e-9)


@pytest.mark.parametrize("dsrs, expected", [
    ((0.10, 0.20), "fails the $0.95$ bar at every $N$"),
    ((0.96, 0.20), r"passes the $0.95$ bar only at $N \in \{7\}$"),
    ((0.97, 0.99), "passes the $0.95$ bar at every $N$"),
])
def test_caption_verdict_follows_the_rows(dsrs, expected):
    from src.fdr.run_dsr import format_tex
    base = dict(T=2267, skew=-1.0, kurtosis=20.0, sr_ann=0.15,
                expected_max_sr_ann=0.5, se_sr_ann=0.33)
    rows = [dict(base, n_trials=n, dsr=d) for n, d in zip((7, 54), dsrs)]
    assert expected in format_tex(rows)
