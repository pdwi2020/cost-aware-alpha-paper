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
