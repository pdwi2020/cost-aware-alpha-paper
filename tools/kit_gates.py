"""Ship gates for a compiled LaTeX document: run on every PDF in the upload kit.

The September kit went out with a placeholder (``[[v3 hash]]``) and an internal
draft letter in it, and the reviewers quoted both back. Each check here is one
way a built document can be wrong while still compiling:

* the final-pass ``.log`` has undefined references or citations, or a box
  overfull by more than ``--max-overfull`` points;
* the PDF embeds Type 3 (bitmap) fonts, which Elsevier's checker rejects;
* the PDF text carries a marker that should never ship: ``[[``, ``TODO``,
  ``XXX``, ``PENDING``, or ``??`` (LaTeX's mark for an unresolved reference),
  or a doubled stop such as ``result..`` or ``tradable?.`` (elsarticle appends
  a full stop to run-in headings that already end in one);
* the TeX prose contains an em dash (house style), outside comments.

    python3 tools/kit_gates.py DIR/main            # checks DIR/main.{log,pdf,tex}
    python3 tools/kit_gates.py DIR/main --pages 1  # and demands one page

Exit status 1 if any gate fails, with one line per problem.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

MARKERS = ("[[", "TODO", "XXX", "PENDING", "??")
_OVERFULL = re.compile(r"^Overfull \\[hv]box \(([\d.]+)pt too (?:wide|high)\) (.*)$", re.M)
_DOUBLED_STOP = re.compile(r"(?<!\.)(?:[A-Za-z)]\.|[?!])\.(?![.\w])")
_UNDEFINED = re.compile(r"^(?:LaTeX|Package \w+) Warning: (?:Reference|Citation) [`'](.+?)' "
                        r"(?:on page \d+ )?undefined", re.M)


def log_problems(log: str, max_overfull_pt: float = 1.0) -> list[str]:
    """Undefined references and citations, and boxes overfull beyond the limit."""
    problems = [f"undefined: {name}" for name in sorted(set(_UNDEFINED.findall(log)))]
    if "There were undefined references" in log and not problems:
        problems.append("undefined references (see log)")
    for pt, where in _OVERFULL.findall(log):
        if float(pt) > max_overfull_pt:
            problems.append(f"overfull {float(pt):.1f}pt {where.strip()}")
    if "Label(s) may have changed" in log:
        problems.append("labels may have changed: the log is not from a final pass")
    return problems


def type3_fonts(pdffonts_output: str) -> list[str]:
    """Names of Type 3 fonts in ``pdffonts`` output (the first two lines are headers)."""
    fonts = []
    for line in pdffonts_output.splitlines()[2:]:
        if re.search(r"\bType 3\b", line):
            fonts.append(line.split()[0])
    return fonts


def text_markers(text: str) -> list[str]:
    """Ship-blocking markers found in the PDF text, with a little context."""
    found = []
    for marker in MARKERS:
        for m in re.finditer(re.escape(marker), text):
            context = text[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")
            found.append(f"marker {marker!r}: ...{context}...")
    for m in _DOUBLED_STOP.finditer(text):
        context = text[max(0, m.start() - 30):m.end() + 10].replace("\n", " ")
        found.append(f"doubled stop: ...{context}...")
    return found


def tex_em_dashes(tex: str) -> list[str]:
    """Lines of TeX prose with an em dash, ignoring comments."""
    hits = []
    for i, line in enumerate(tex.splitlines(), start=1):
        body = re.sub(r"(?<!\\)%.*", "", line)
        if "---" in body or "—" in body:
            hits.append(f"em dash at line {i}: {body.strip()[:70]}")
    return hits


def check(stem: Path, pages: int | None = None, max_overfull_pt: float = 1.0) -> list[str]:
    log, pdf, tex = (stem.with_suffix(s) for s in (".log", ".pdf", ".tex"))
    for f in (log, pdf):
        if not f.exists():
            return [f"missing {f.name}"]
    problems = log_problems(log.read_text(errors="replace"), max_overfull_pt)
    fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True, check=True).stdout
    problems += [f"Type 3 font: {name}" for name in type3_fonts(fonts)]
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                          capture_output=True, text=True, check=True).stdout
    problems += text_markers(text)
    if tex.exists():
        problems += tex_em_dashes(tex.read_text())
    if pages is not None:
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
        n = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
        if n != pages:
            problems.append(f"{n} pages, expected {pages}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stem", type=Path, help="path without extension, e.g. build/main")
    ap.add_argument("--pages", type=int, help="required page count")
    ap.add_argument("--max-overfull", type=float, default=1.0, help="largest tolerated overfull box, pt")
    args = ap.parse_args()
    problems = check(args.stem, args.pages, args.max_overfull)
    for p in problems:
        print(f"  [GATE] {args.stem.name}: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
