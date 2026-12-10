"""tools/check_coherence.py: headline macros resolve to their manifest keys."""


def test_macro_bindings_pass_fail_on_wrong_alias_and_stale_value(monkeypatch):
    from tools import check_coherence as cc
    from tools.regenerate_numbers import format_value, sanitise_key
    key = "pbo_selection_path.track_a.selection_path_54_wf.pbo"
    monkeypatch.setattr(cc, "MACRO_BINDINGS", (("PBO", "PboWf", key),))
    manifest = {key: {"value": 0.4937}}
    macro, shown = sanitise_key(key), format_value(0.4937, key)
    tex = r"PBO is $\PboWf$."
    good_alias = rf"\newcommand{{\PboWf}}{{\{macro}}}"
    gen = f"\\providecommand{{\\{macro}}}{{0.111}}\n\\renewcommand{{\\{macro}}}{{{shown}}}\n"
    assert cc.check_macro_bindings(tex, good_alias, gen, manifest)[0][1] == "PASS"
    wrong_alias = r"\newcommand{\PboWf}{\PboSomethingElse}"
    assert cc.check_macro_bindings(tex, wrong_alias, gen, manifest)[0][1] == "FAIL"
    stale = f"\\renewcommand{{\\{macro}}}{{0.341}}\n"
    assert cc.check_macro_bindings(tex, good_alias, stale, manifest)[0][1] == "FAIL"
    assert cc.check_macro_bindings("no macro here", good_alias, gen, manifest)[0][1] == "WARN"


def _tokens(tmp_path, body, preamble=r"\usepackage[linkcolor=blue!70!black]{hyperref}"):
    from tools import check_coherence as cc
    tex = tmp_path / "main.tex"
    tex.write_text(f"{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n")
    return [(t, line) for _, t, _, line in cc.extract_tex_numbers(tex)]


def test_preamble_citation_keys_urls_and_index_name_are_not_quantities(tmp_path):
    body = (r"BH~\citep{bh1995,bhy2001} on the S\&P\,500 and S\&P-500 "
            r"(see \url{https://x.org/a42} and Eq.~\eqref{eq:7}) gives 0.123.")
    assert [t for t, _ in _tokens(tmp_path, body)] == ["0.123"]


def test_typed_ok_covers_only_its_tokens_in_its_sentence():
    from tools import check_coherence as cc
    assert cc.typed_ok_reason(r"with 80\% power the test needs", "80")
    assert cc.typed_ok_reason(r"power at the 80th draw is 0.81", "80") is None
    assert cc.typed_ok_reason(r"Vellore~632014, India", "632014") == "postal code"
    assert cc.typed_ok_reason(r"Vellore~632014, India", "7") is None


def test_typed_ok_is_per_file():
    from tools import check_coherence as cc
    line = r"trailing 63-day volatility"
    assert cc.typed_ok_reason(line, "63", cc.TYPED_OK["supplementary"])
    assert cc.typed_ok_reason("Vellore~632014", "632014", cc.TYPED_OK["supplementary"]) is None


def test_only_whole_numbers_are_tokens(tmp_path):
    body = (r"minimum height=1.85cm at \$100M, $r_{252d}$, Python 3.14.3; "
            r"the Sharpe ratio is 0.5. Costs are $-0.048$ and 12{,}870 splits.")
    assert [t for t, _ in _tokens(tmp_path, body)] == ["0.5", "-0.048", "12", "870"]


NEW = "2026-12-10T05:00:00+00:00"


def _num(lineno, token, line):
    from tools import check_coherence as cc
    return (lineno, token, cc._normalise_number(token), line)


def test_typed_ok_wins_over_a_coincidental_manifest_match():
    from tools import check_coherence as cc
    entries = [(r"q=0\.10", {"0.10"}, "FDR level")]
    index = {"0.1": [("ablation.track_a.all_equal.is.gross_sr", NEW)]}
    out = cc.classify_numbers([_num(1, "0.10", "BH at $q=0.10$")], entries, index)
    assert out["typed_ok"] == [(1, "0.10")] and out["matched"] == []
    assert out["used_patterns"] == {r"q=0\.10"}


def test_fresh_since_flags_numbers_backed_only_by_old_keys():
    from tools import check_coherence as cc
    index = {"621": [("validation.panel.n_validated", "2026-09-17T20:53:46+00:00")],
             "3.44": [("forward.track_a.mds_ann", "2026-12-05T18:09:43+00:00")],
             "0.544": [("pbo_selection_path.track_a.wf.pbo", NEW)]}
    nums = [_num(1, "621", "621 tickers"), _num(2, "3.44", "MDS 3.44"),
            _num(3, "0.544", "PBO 0.544")]
    out = cc.classify_numbers(nums, [], index,
                              fresh_since=cc._parse_stamp("2026-12-10T02:48:00+00:00"))
    # forward.* is written once by the hash-gated runner, so its age is expected
    assert out["stale_backed"] == [(1, "621", "validation.panel.n_validated")]
    assert len(out["matched"]) == 3


def test_previous_manifest_flags_a_value_left_behind():
    from tools import check_coherence as cc
    previous = {"universe.funnel.is_tickers": {"value": 783}}
    current = {"universe.funnel.is_tickers": {"value": 777}, "other.count": {"value": 783}}
    index = {"783": [("other.count", NEW)]}
    out = cc.classify_numbers([_num(1, "783", "Of the 783~tickers")], [], index,
                              previous=previous, current=current)
    assert out["moved"] == [(1, "783", "universe.funnel.is_tickers")]


def test_moved_check_skips_short_numbers_and_unmoved_keys():
    from tools import check_coherence as cc
    previous = {"a.gross_sr": {"value": 0.0988}, "b.count": {"value": 132}}
    current = {"a.gross_sr": {"value": 0.054}, "b.count": {"value": 132}}
    index = {"0.1": [("c", NEW)], "132": [("b.count", NEW)]}
    nums = [_num(1, "0.10", "at 0.10"), _num(2, "132", "132 windows")]
    out = cc.classify_numbers(nums, [], index, previous=previous, current=current)
    assert out["moved"] == []


def test_significant_digits():
    from tools import check_coherence as cc
    assert [cc.significant_digits(t) for t in ("0.0135", "35.0", "100", "2,267", "-0.5", "+0.666")] \
        == [3, 3, 1, 4, 1, 3]


def test_manifest_index_rounds_floats_and_skips_booleans(tmp_path):
    import json
    from tools import check_coherence as cc
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({
        "x.sr": {"value": -0.068093, "timestamp": NEW},
        "x.flag": {"value": True, "timestamp": NEW},
        "x.list": {"value": [3, "a"], "timestamp": NEW},
    }))
    index = cc.load_manifest_index(path)
    assert ("x.sr", NEW) in index["-0.068"] and ("x.sr", NEW) in index["-0.07"]
    assert ("x.list", NEW) in index["3"]
    assert not any(k == "x.flag" for keys in index.values() for k, _ in keys)
