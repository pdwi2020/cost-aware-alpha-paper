"""The naive ML baseline trains on the specified features only."""

import numpy as np
import pandas as pd

from src.baselines.run_ml_baseline import model_input_cols
from src.features.feature_spec import ADDED_INTERACTIONS, DROPPED, KEPT_FEATURES

SPEC = [c for c in list(KEPT_FEATURES) + list(ADDED_INTERACTIONS) if c not in DROPPED]
NON_INPUTS = ["target_track_a", "target_track_b", "s0_eligible", "regime_vix", "ticker_id"]


def _panel(columns):
    return pd.DataFrame(np.zeros((2, len(columns))), columns=columns)


def test_inputs_exclude_targets_eligibility_flag_and_vix_level():
    cols = model_input_cols(_panel(NON_INPUTS + SPEC[::-1]))
    assert cols == SPEC
    assert not set(cols) & set(NON_INPUTS)


def test_specified_features_missing_from_the_panel_are_skipped():
    present = [c for c in SPEC if c not in ("vol_am", "vol_pm")]
    cols = model_input_cols(_panel(present + ["s0_eligible", "regime_vix"]))
    assert cols == present
    assert len(cols) == len(SPEC) - 2
