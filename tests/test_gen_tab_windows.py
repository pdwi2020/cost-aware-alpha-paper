"""tests/test_gen_tab_windows.py: the generated window/capacity tables are well-formed LaTeX.

A \\cmidrule without a column range ({3} instead of {3-3}) sends booktabs into
an endless loop and the manuscript build never finishes, with no error on the
terminal. These tests render every table the generator writes from a stub
manifest and check the structure: every \\cmidrule has an a-b range inside the
table, and every row has as many cells as the column specification.

    python3 -m pytest tests/test_gen_tab_windows.py -q
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import gen_tab_windows as gen  # noqa: E402


def _stub_get(key):
    if key.endswith("classification"):
        return "inconclusive"
    if key.endswith("n_days"):
        return 144.0
    return 0.1234


def _n_columns(spec: str) -> int:
    spec = re.sub(r"[pmb]\{[^}]*\}", "c", spec)          # p{3cm} -> one column
    spec = re.sub(r"[@!>]\{[^}]*\}|\|", "", spec)
    return len(re.findall(r"[lcrX]", spec))


def _cells(row: str) -> int:
    n = 0
    for cell in row.split("&"):
        m = re.search(r"\\multicolumn\{(\d+)\}", cell)
        n += int(m.group(1)) if m else 1
    return n


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("tabs")
    mp = pytest.MonkeyPatch()
    mp.setattr(gen, "get", _stub_get)
    for name in ("OUT_OOS", "OUT_CAP", "OUT_CAP_ETA", "OUT_INF"):
        mp.setattr(gen, name, out / getattr(gen, name).name)
    gen.oos_inference_table()
    gen.windows_table()
    gen.capacity_table()
    mp.undo()
    return {p.name: p.read_text() for p in out.glob("*.tex")}


def test_all_tables_written(tables):
    assert set(tables) == {"tab_oos.tex", "tab_capacity.tex", "tab_capacity_eta.tex",
                           "tab_oos_inference.tex"}


@pytest.mark.parametrize("name", ["tab_oos.tex", "tab_capacity.tex", "tab_capacity_eta.tex",
                                  "tab_oos_inference.tex"])
def test_table_structure(tables, name):
    tex = tables[name]
    spec = re.search(r"\\begin\{tabular\}\{(.*)\}\s*$", tex, re.M).group(1)
    ncol = _n_columns(spec)
    body = tex.split(r"\toprule", 1)[1].split(r"\bottomrule", 1)[0]
    for rng in re.findall(r"\\cmidrule(?:\([lr]+\))?\{([^}]*)\}", body):
        m = re.fullmatch(r"(\d+)-(\d+)", rng)
        assert m, f"{name}: \\cmidrule{{{rng}}} has no a-b column range"
        a, b = map(int, m.groups())
        assert 1 <= a <= b <= ncol, f"{name}: \\cmidrule{{{rng}}} outside {ncol} columns"
    body = re.sub(r"\\(cmidrule(\([lr]+\))?\{[^}]*\}|midrule|addlinespace)", "", body)
    rows = [r.strip() for r in body.split(r"\\") if r.strip() and not r.strip().startswith("%")]
    assert rows, name
    for r in rows:
        assert _cells(r) == ncol, f"{name}: row has {_cells(r)} cells, spec has {ncol}: {r[:80]}"
