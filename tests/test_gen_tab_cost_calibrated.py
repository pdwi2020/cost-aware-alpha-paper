"""Tests for tools/gen_tab_cost_calibrated.py on a synthetic stage output."""

from __future__ import annotations

import pandas as pd
import pytest

from tools.gen_tab_cost_calibrated import borrow_label, headline, spread_label, table

AR = "Abdi-Ranaldo stock-day half-spread (21d, lagged 2)"
CS = "Corwin-Schultz stock-day half-spread (21d median, lagged 1)"


def _frame():
    def row(scenario, source, eta, borrow, net, cls, cost, spread, grid):
        return {"scenario": scenario, "spread_source": source, "impact_coeff": eta,
                "borrow": borrow, "T": 2267, "net_sharpe": net, "net_ci95_lo": net - 0.6,
                "net_ci95_hi": net + 0.6, "classification": cls, "mean_cost_bps": cost,
                "spread_bps_of_cost": spread, "is_grid_point": grid}
    rows = [row("optimistic_fixed", "fixed 3 bps half-spread", 0.10,
                "zero (config borrow_cost_easy_bps=0)", 0.07, "inconclusive", 0.82, 0.63, False),
            row("calibrated", AR, 0.142, "25 GC / 300 HTB", -1.28, "significantly_negative",
                4.69, 4.34, False),
            row("conservative", CS, 0.50, "25 GC / 500 HTB stress", -1.33,
                "significantly_negative", 4.83, 3.76, False)]
    rows += [row("impact_grid", AR, eta, "25 GC / 300 HTB", -1.2 - eta / 2,
                 "significantly_negative", 4.5 + eta, 4.34, True)
             for eta in (1.0, 0.05, 0.142)]               # deliberately unsorted
    return pd.DataFrame(rows)


INFO = {"window": {"start": "2013-01-01", "end": "2021-12-31"}, "bootstrap_B": 10000,
        "sr_star": 0.5, "any_scenario_clears_sr_star": False,
        "cost_diagnostics": {
            "abdi_ranaldo": {"median_bps": 10.71, "p25_bps": 0.5, "p75_bps": 36.8},
            "corwin_schultz": {"median_bps": 16.9, "p25_bps": 4.5, "p75_bps": 28.7}}}


def test_labels():
    assert spread_label("fixed 3 bps half-spread") == "fixed $3\\bps$"
    assert spread_label(AR) == "Abdi-Ranaldo"
    assert borrow_label("25 GC / 500 HTB stress") == "25/500"
    assert borrow_label("zero (config borrow_cost_easy_bps=0)") == "$0$"
    with pytest.raises(ValueError):
        spread_label("quoted spread")


def test_table_rows_in_grid_order():
    tex = table(_frame(), INFO)
    rows = [ln for ln in tex.splitlines() if ln.endswith("\\\\") and "&" in ln
            and not ln.startswith(("Scenario", "\\multicolumn"))]
    assert len(rows) == 6
    assert [r.split(" & ")[0] for r in rows[3:]] == ["$\\eta=0.05$", "$\\eta=0.142$", "$\\eta=1.00$"]
    assert "significantly negative" in tex and "significantly_negative" not in tex
    assert "$\\mathbf{+0.070}$" in rows[0]                      # optimistic row in bold
    assert "$T=2267$" in tex and "10,000 draws" in tex


def test_headline_keys():
    h = headline(_frame(), INFO)
    assert h["costs.calibrated.net_sharpe"] == -1.28
    assert h["costs.optimistic.classification"] == "inconclusive"
    assert h["costs.impact_grid.eta_min"] == 0.05 and h["costs.impact_grid.eta_max"] == 1.0
    assert h["costs.impact_grid.net_sharpe_at_eta_max"] == pytest.approx(-1.7)
    assert h["costs.impact_grid.classification"] == "significantly_negative"
    # (4.34 - 0.63) / (4.69 - 0.82) = 95.9%
    assert h["costs.calibrated.cost_rise_spread_share_pct"] == 96
    assert h["costs.spread.corwin_schultz.p75_bps"] == 28.7
