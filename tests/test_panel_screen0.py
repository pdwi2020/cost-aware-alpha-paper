"""The panel's Screen 0 uses event-dated daily membership (spec v3/v4 primary universe).

Panels built before 2026-12-09 used the retired annual snapshot files, which
end in 2025: every 2026 row was ineligible and the 2013-2021 universe missed
16% of member-days.
"""

import pandas as pd
import pytest

import src.features.build_features_all as bfa
from src.data.screen0 import screen0_eligibility


def test_pit_routes_to_daily_membership(monkeypatch):
    called = []
    monkeypatch.setattr(bfa.universe_v3, "screen0_daily", lambda d: called.append("daily") or pd.Series(dtype=bool))

    def annual(*args, **kwargs):
        raise AssertionError("the primary universe must not use screen0_eligibility's annual path")

    monkeypatch.setattr(bfa, "screen0_eligibility", annual)
    bfa.screen0_series(pd.DataFrame(), "pit")
    assert called == ["daily"]


def test_liquidity_universe_reads_no_membership(monkeypatch):
    seen = {}
    monkeypatch.setattr(bfa, "screen0_eligibility",
                        lambda d, sp500_dir, universe: seen.update(dir=sp500_dir, universe=universe))

    def daily(_):
        raise AssertionError("liquidity universe must not read membership")

    monkeypatch.setattr(bfa.universe_v3, "screen0_daily", daily)
    bfa.screen0_series(pd.DataFrame(), "liquidity")
    assert seen == {"dir": None, "universe": "liquidity"}


@pytest.fixture
def two_names(tmp_path):
    dates = pd.bdate_range("2025-11-03", "2026-02-27")
    daily = pd.DataFrame([(t, d, 50.0, 1e6) for t in ("AAA", "BBB") for d in dates],
                         columns=["ticker", "date", "close", "volume"])
    # AAA is a member throughout; BBB joins the index on 2026-02-02.
    mem = pd.DataFrame([("AAA", d) for d in dates] + [("BBB", d) for d in dates if d >= pd.Timestamp("2026-02-02")],
                       columns=["ticker", "date"])
    path = tmp_path / "membership_daily.parquet"
    mem.to_parquet(path)
    return daily, path


def test_daily_membership_admits_2026_and_lags_one_day(two_names):
    daily, path = two_names
    elig = screen0_eligibility(daily, None, universe="pit", granularity="daily", membership_daily_path=path)
    aaa = elig.xs("AAA", level="ticker")
    assert aaa.loc["2026-01-02":].all(), "a continuing member must stay eligible into 2026"
    bbb = elig.xs("BBB", level="ticker")
    assert not bbb.loc[:"2026-02-02"].any(), "membership is lagged one trading day"
    assert bbb.loc["2026-02-03":].all()
