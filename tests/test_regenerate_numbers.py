"""tests/test_regenerate_numbers.py — manifest to LaTeX macros.

Every manuscript number should trace to a manifest key, so this emitter is the
gate that makes that possible: it must format by quantity, refuse to mangle
structured entries, and never let two keys silently share one macro.

    python3 -m pytest tests/test_regenerate_numbers.py -q
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.regenerate_numbers import (  # noqa: E402
    build_lines,
    format_value,
    main,
    sanitise_key,
)


class TestKeySanitisation:
    """Macro names must stay stable: existing references depend on them."""

    def test_known_mappings(self):
        # capitalize() lowercases the rest of each part, so an inner capital
        # does not survive. Pinned deliberately: changing it would silently
        # break every existing \Macro reference in the manuscript.
        assert sanitise_key("oos.trackB.net_sharpe") == "OosTrackbNetSharpe"
        assert sanitise_key("fdr.track_a.n_selected") == "FdrTrackANSelected"

    def test_digits_are_spelled_out_not_stripped(self):
        """Digits must survive as words, because a macro name cannot hold them.

        Stripping them collapsed distinct keys onto one macro: every ARV
        threshold became ``SensitivityTrackAArvp`` and every capacity tier
        became ``BacktestTrackACapacityAummNetSharpe``, so a reference meant
        for ARV at the economic threshold silently resolved to ARV at 0.15.
        """
        assert sanitise_key("ta_fdr.track_a.p95") == "TaFdrTrackAPNineFive"

    def test_distinct_numeric_keys_get_distinct_macros(self):
        names = {sanitise_key(f"sensitivity.track_a.arv_{s}")
                 for s in ("0", "0p15", "0p3", "0p5", "0p75")}
        assert len(names) == 5, f"collision among ARV thresholds: {sorted(names)}"

    def test_non_alphanumeric_is_still_stripped(self):
        assert sanitise_key("a.b-c_d") == "ABCD"

    def test_empty_key_has_a_fallback(self):
        assert sanitise_key("...") == "UnknownKey"


class TestFormatting:

    def test_sharpe_gets_a_sign_and_three_decimals(self):
        assert format_value(0.18812, "synthesis.track_a.is_net_sharpe") == "+0.188"
        assert format_value(-0.607, "synthesis.track_a.exploratory_net_sharpe") == "-0.607"

    def test_t_statistics_tau_and_power_are_short(self):
        assert format_value(-6.40429, "anatomy.vol_21d.track_a.naive_t") == "-6.40"
        assert format_value(-3.3191, "anatomy.vol_21d.track_a.hac_t") == "-3.32"
        assert format_value(0.571428, "wfopt.w1m.kendall_tau_mean") == "0.571"
        assert format_value(0.132, "tafdr_power.track_a.k1.s0p5.power_bh") == "0.132"

    def test_panel_validation_correlations(self):
        assert format_value(0.999494, "validation.panel.yfinance.corr_median") == "0.9995"
        assert format_value(0.995043, "validation.panel.yfinance.corr_p05") == "0.995"
        assert format_value(0.494507, "validation.panel.yfinance.worst_1_corr") == "0.49"
        assert format_value(0.325104, "validation.panel.minute.corr_median") == "0.33"
        assert format_value(-82.07, "validation.panel.yfinance.worst_1_ours_pct") == "-82"
        assert format_value(61.2, "validation.panel.yfinance.worst_2_theirs_pct") == "+61"

    def test_tiny_p_values_collapse(self):
        assert format_value(0.0000004, "fdr.track_a.p_value") == "< 0.001"
        assert format_value(0.615, "synthesis.track_a.locked_oos_pvalue") == "0.615"

    def test_percentages_get_two_decimals(self):
        assert format_value(96.2571, "universe.coverage_pct") == "96.26"

    def test_large_counts_get_separators(self):
        assert format_value(2119199, "universe.member_days") == "2,119,199"
        assert format_value(30, "features.n") == "30"

    def test_booleans_and_nan(self):
        assert format_value(True, "backtest.track_b.deployable") == "true"
        assert format_value(float("nan"), "x.y") == r"\textit{n/a}"

    def test_strings_are_latex_escaped(self):
        assert format_value("spec_hash & 100%", "note") == r"spec\_hash \& 100\%"


class TestBuildLines:

    def _manifest(self):
        return {
            "synthesis.track_a.is_net_sharpe": {"value": 0.188, "stage": "battery",
                                                "track": "track_a", "spec_hash": "abc12345"},
            "fdr.track_a.per_feature": {"value": {"a": 1, "b": 2}, "stage": "fdr"},
            "fdr.track_a.n_selected": {"value": 12, "stage": "fdr"},
            "nulled.entry": {"value": None, "stage": "fdr"},
        }

    def test_structured_entries_are_skipped_and_listed(self):
        lines, report = build_lines(self._manifest(), Path("m.json"))
        text = "\n".join(lines)
        assert report["skipped_structured"] == ["fdr.track_a.per_feature"]
        assert "fdr.track_a.per_feature" in text          # visible in the header
        assert "FdrTrackAPerFeature}" not in text          # but not emitted as a macro
        assert "{'a': 1" not in text                       # and never a printed dict

    def test_scalars_are_emitted_with_both_commands(self):
        lines, report = build_lines(self._manifest(), Path("m.json"))
        text = "\n".join(lines)
        assert r"\providecommand{\SynthesisTrackAIsNetSharpe}{+0.188}" in text
        assert r"\renewcommand{\SynthesisTrackAIsNetSharpe}{+0.188}" in text
        assert r"\renewcommand{\FdrTrackANSelected}{12}" in text
        assert report["n_emitted"] == 2
        assert report["skipped_null"] == ["nulled.entry"]

    def test_collisions_get_distinct_macros_not_silent_overwrite(self):
        manifest = {
            "fdr.track_a.n_selected": {"value": 12},
            "fdr.track-a.n-selected": {"value": 99},     # sanitises identically
        }
        lines, report = build_lines(manifest, Path("m.json"))
        text = "\n".join(lines)
        assert report["collisions"]
        # Both values survive under distinct macro names. Which key takes the
        # unsuffixed name follows sorted() order ("-" sorts before "_"), so the
        # test pins that both exist rather than which got which.
        assert r"\renewcommand{\FdrTrackANSelected}{99}" in text
        assert r"\renewcommand{\FdrTrackANSelectedB}{12}" in text

    def test_spec_hash_recorded_in_header(self):
        lines, _ = build_lines(self._manifest(), Path("m.json"))
        assert any("Spec hash(es): abc12345" in ln for ln in lines)


class TestCli:

    def test_writes_file_and_is_idempotent(self, tmp_path):
        manifest = {"a.b": {"value": 1.5, "stage": "s"}}
        mpath = tmp_path / "manifest.json"
        mpath.write_text(json.dumps(manifest))
        out = tmp_path / "generated.tex"

        assert main(["--manifest", str(mpath), "--out", str(out)]) == 0
        first = out.read_text().split("% Generated:")[1].split("\n", 1)[1]
        assert main(["--manifest", str(mpath), "--out", str(out)]) == 0
        second = out.read_text().split("% Generated:")[1].split("\n", 1)[1]
        assert first == second                    # only the timestamp differs

    def test_strict_fails_on_collisions(self, tmp_path):
        mpath = tmp_path / "m.json"
        mpath.write_text(json.dumps({"a.b_c": {"value": 1}, "a.b-c": {"value": 2}}))
        out = tmp_path / "g.tex"
        assert main(["--manifest", str(mpath), "--out", str(out), "--strict"]) == 2

    def test_strict_fails_on_empty_manifest(self, tmp_path):
        mpath = tmp_path / "m.json"
        mpath.write_text("{}")
        out = tmp_path / "g.tex"
        assert main(["--manifest", str(mpath), "--out", str(out), "--strict"]) == 2


class TestCountsStoredAsFloats:
    """A day count read back from parquet is a float; it must print as a count."""

    @pytest.mark.parametrize("key,value,expected", [
        ("forward.track_a.n_days", 167.0, "167"),
        ("window.x.track_a.net_sharpe_nw_maxlags", 4.0, "4"),
        ("anatomy.ret_5d.track_a.family_size", 30.0, "30"),
        ("pbo.n_splits", 12870.0, "12,870"),
    ])
    def test_integral_counts_print_as_integers(self, key, value, expected):
        assert format_value(value, key) == expected

    @pytest.mark.parametrize("key,value,expected", [
        ("window.x.track_a.net_sharpe", 0.0, "+0.000"),        # a Sharpe of exactly 0
        ("fdr.block_length", 21.0, "21.0000"),                  # not a count key
        ("forward.track_a.n_days", 166.5, "166.5000"),          # not integral
    ])
    def test_everything_else_keeps_its_format(self, key, value, expected):
        assert format_value(value, key) == expected


def test_min_detectable_sharpe_is_unsigned():
    assert format_value(3.4415, "forward.track_a.min_detectable_sharpe") == "3.44"
    assert format_value(-0.2044, "forward.track_a.net_sharpe") == "-0.204"


def test_dsr_and_pbo_are_unsigned_probabilities():
    assert format_value(0.017799, "dsr_table.track_a.n54.dsr") == "0.018"
    assert format_value(6.6e-05, "pbo_selection_path.track_a.selection_path_54_wf.deployed_dsr") == "< 0.001"
    assert format_value(0.28671, "pbo_selection_path.track_a.fullis_2013_2021.pbo") == "0.287"
    # the expected maximum Sharpe keeps its sign; its standard error does not
    assert format_value(0.77075, "dsr_table.track_a.n54.e_max_sr_ann") == "+0.771"
    assert format_value(0.33429, "dsr_table.track_a.n54.se_sr_ann") == "0.334"


def test_power_days_years_and_class_labels():
    assert format_value(7911.67, "window.locked_oos_2025.track_a.days_required_sr05") == "7912"
    assert format_value(21977, "power.required_days.sr030") == "21,977"
    assert format_value(31.4, "power.required_years.sr050") == "31.4"
    assert format_value("practically_null",
                        "window.locked_oos_2025.track_a.classification") == "practically null"


def test_bps_and_turnover_precision():
    assert format_value(207.8969, "backtest.track_a.capacity.aum_100M.cost_drag_bps") == "208"
    assert format_value(0.1361, "anatomy.ret_252d.track_a.screen2.cost_bps_per_day") == "0.14"
    assert format_value(52.6629, "backtest.track_a.is_annual_turnover_weekly") == "52.7"
    # a Sharpe key that merely mentions turnover elsewhere keeps the Sharpe rule
    assert format_value(0.0683, "backtest.track_a.capacity.aum_100M.net_sharpe") == "+0.068"


def test_cost_scenario_keys():
    assert format_value(0.142, "costs.calibrated.eta") == "0.142"
    assert format_value(1.0, "costs.impact_grid.eta_max") == "1.00"
    assert format_value(0.1, "costs.optimistic.eta") == "0.10"
    assert format_value(10.7134, "costs.spread.abdi_ranaldo.median_bps") == "10.7"
    assert format_value(0.5, "costs.spread.abdi_ranaldo.p25_bps") == "0.5"
    assert format_value(4.6859, "costs.calibrated.mean_cost_bps") == "4.69"
    assert format_value(-1.2784, "costs.calibrated.net_sharpe_ci95_lo") == "-1.278"


def test_arv_prints_as_whole_percent_and_thresholds_stay_distinct():
    assert format_value(0.21666666, "sensitivity.track_a.arv_0") == "22"
    assert format_value(0.0, "sensitivity.track_a.arv_0p5") == "0"
    names = {sanitise_key(f"sensitivity.track_a.arv_{t}") for t in ("0", "0p15", "0p3", "0p5", "0p75")}
    assert len(names) == 5


def test_feature_name_values_print_in_typewriter_with_escaped_underscore():
    assert format_value("vol_21d", "anatomy.track_a.example_feature") == r"\texttt{vol\_21d}"
    assert format_value("corr_XLV", "factor_hedge.track_a.max_hedged_feature") == r"\texttt{corr\_XLV}"


def test_turnover_split_prints_percent_and_multiples():
    assert format_value(0.4569, "backtest.track_a.turnover.signal_driven_frac") == "46"
    assert format_value(24.0445, "backtest.track_a.turnover.rebalancing_driven_annual") == "24.0"


def test_aci_coverage_prints_one_decimal():
    assert format_value(88.4321, "aci.track_a.static_mean_pct") == "88.4"


def test_brier_metrics_formatting():
    assert format_value(0.0104, "calibration.logistic.bss_uncalibrated") == "+0.010"
    assert format_value(0.24741, "calibration.logistic.brier_uncalibrated") == "0.2474"


def test_baseline_cost_drag_prints_whole_bps():
    assert format_value(310.368, "battery.baselines.Reversal_L_S_5d.IS_2013_21.cost_drag") == "310"


def test_logo_contribution_is_signed_sharpe():
    assert format_value(0.15564, "attribution.track_a.sector.logo_contribution") == "+0.156"


def test_sharpe_rule_reads_the_field_not_the_path():
    # "sharpe" here names the objective, not the quantity.
    assert format_value(36.835, "wfopt.w1m.sharpe.caval.max_dd_pct") == "36.84"
    assert format_value(-0.356, "wfopt.w1m.sharpe.caval.net_sharpe") == "-0.356"


def test_conformal_gate_formats():
    assert format_value(0.347, "conformal_gate.track_b.gated_v1.frac_days_derisked") == "34.7"
    assert format_value(0.456, "conformal_gate.track_b.gated_v1.calmar") == "0.456"
    assert format_value(0.6978, "conformal_gate.track_b.m_stressed_v1") == "0.70"
