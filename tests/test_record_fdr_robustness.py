"""tools/record_synthesis.fdr_robustness_counts: placebo and embargo counts."""

import pandas as pd

from tools.record_synthesis import fdr_robustness_counts


def test_counts_split_noise_from_real_and_copy_embargo_columns():
    placebo = pd.DataFrame({
        "track": ["track_a"] * 5,
        "feature": ["f1", "f2", "f3", "PLACEBO_00", "PLACEBO_01"],
        "is_placebo": [False, False, False, True, True],
        "rejected": [True, True, False, True, False],
    })
    embargo = pd.DataFrame([{"track": "track_a", "baseline_n": 3, "embargoed_n": 2,
                             "stable_n": 2, "gained_n": 0, "lost_n": 1}])
    out = fdr_robustness_counts(placebo, embargo)
    assert out["fdr.track_a.placebo.n_placebo"] == 2
    assert out["fdr.track_a.placebo.n_placebo_rejected"] == 1
    assert out["fdr.track_a.placebo.n_real_rejected"] == 2
    assert out["fdr.track_a.embargo.lost_n"] == 1
    assert out["fdr.track_a.embargo.embargoed_n"] == 2
    assert all(isinstance(v, int) for v in out.values())
