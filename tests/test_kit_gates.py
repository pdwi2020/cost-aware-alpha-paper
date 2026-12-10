"""Ship gates for compiled documents (tools/kit_gates.py)."""

from tools.kit_gates import log_problems, tex_em_dashes, text_markers, type3_fonts


def test_log_reports_undefined_references_and_citations_once():
    log = ("LaTeX Warning: Reference `tab:x' on page 3 undefined on input line 10.\n"
           "LaTeX Warning: Reference `tab:x' on page 4 undefined on input line 12.\n"
           "LaTeX Warning: Citation `smith2020' on page 5 undefined on input line 20.\n")
    assert log_problems(log) == ["undefined: smith2020", "undefined: tab:x"]


def test_log_tolerates_small_overfull_boxes_only():
    log = ("Overfull \\hbox (0.8pt too wide) in paragraph at lines 1--2\n"
           "Overfull \\hbox (3.4pt too wide) in paragraph at lines 5--9\n"
           "Overfull \\vbox (12.0pt too high) has occurred while \\output is active\n")
    assert log_problems(log) == ["overfull 3.4pt in paragraph at lines 5--9",
                                 "overfull 12.0pt has occurred while \\output is active"]


def test_log_flags_a_non_final_pass():
    assert log_problems("LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.")


def test_type3_fonts_skip_the_header():
    out = ("name                                 type              encoding         emb sub uni\n"
           "------------------------------------ ----------------- ---------------- --- --- ---\n"
           "ABCDEF+CMR10                         Type 1            Builtin          yes yes no\n"
           "[none]                               Type 3            Custom           yes no  no\n")
    assert type3_fonts(out) == ["[none]"]


def test_text_markers_find_placeholders_and_unresolved_refs():
    found = text_markers("see Table ?? and the [[v3 hash]] here; TODO later")
    assert [f.split(":")[0] for f in found] == ["marker '[['", "marker 'TODO'", "marker '??'"]
    assert text_markers("a clean sentence, p = 0.05.") == []


def test_em_dashes_ignore_comments_and_escaped_percent():
    tex = "fine -- en dash\n% a comment --- here\nbad---dash\n50\\% then — bad\n"
    assert [h.split(":")[0] for h in tex_em_dashes(tex)] == ["em dash at line 3", "em dash at line 4"]


def test_text_markers_catch_doubled_stops_but_not_ellipses_or_abbreviations():
    found = text_markers("The gap.. Each piece. Screen 2: is it tradable?. The same, e.g. here... and so on")
    assert [f.split(":")[0] for f in found] == ["doubled stop", "doubled stop"]
    assert text_markers("U.S. data, i.e. this; wait... then 1..10 and Fig. 2.") == []
