"""BH/BHY adjusted p-values must survive an untestable (NaN) hypothesis."""

import numpy as np

from src.fdr.bh_correction import benjamini_hochberg, bhy_procedure


def test_nan_p_value_does_not_poison_adjusted_p():
    p = np.array([0.001, 0.001, 0.02, np.nan, 0.4])
    for proc in (benjamini_hochberg, bhy_procedure):
        reject, adj = proc(p, q=0.10)
        assert not np.isnan(adj).any()
        assert not reject[3]


def test_nan_counts_toward_family_size_and_not_rejection():
    p = np.array([0.001, 0.002, np.nan])
    reject, adj = benjamini_hochberg(p, q=0.10)
    assert list(reject) == [True, True, False]
    # m = 3: adj = p * m / rank, made monotone
    assert np.isclose(adj[0], 0.001 * 3 / 1) or np.isclose(adj[0], 0.002 * 3 / 2)
    assert adj[2] == 1.0
