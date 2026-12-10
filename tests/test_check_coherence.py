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
