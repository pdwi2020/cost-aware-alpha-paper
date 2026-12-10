#!/usr/bin/env bash
# Build the upload kit for the revised manuscript (RINENG-D-26-20278, R2): one
# zip, every PDF compiled here from source, gated, stamped, and rebuilt from a
# clean extraction before the script reports success.
#
# Why it is built this way. The September upload was an intermediate zip, not
# the final kit, and it carried the internal task list and a draft letter; the
# reviewers quoted both back. paper/ still holds September PDFs and logs, so:
#   * nothing from paper/ is shipped unless it is a declared TeX source; every
#     PDF is compiled in an empty directory;
#   * the zip holds only the files listed in its 00_READ_FIRST.txt, no notes;
#   * exactly one upload zip may exist under paper/submission/ (earlier R2 zips
#     are moved to paper/submission/archive/; any other zip stops the build);
#   * each PDF's metadata Subject carries the build stamp (git SHA, UTC time),
#     and the zip's SHA-256 is written beside it.
#
#   bash scripts/build_submission_kits.sh
#   COHERENCE_ARGS="--fresh-since 2026-12-10T02:48:00+00:00" bash scripts/build_submission_kits.sh

set -uo pipefail
cd "$HOME/ML_Paper" || exit 1

PAPER="paper"
OUT="paper/submission/RINENG_R2"
ARCHIVE="paper/submission/archive"
REVIEWED="$OUT/reviewed_version/main.tex"     # the version the reviewers read
DATE="$(date +%Y-%m-%d)"
ZIP="$OUT/CAVAL_RINENG_R2_upload_${DATE}.zip"
WORK="$(mktemp -d)"
BUILD="$WORK/build"; KIT="$WORK/kit"
trap 'rm -rf "$WORK"' EXIT

say() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }

# --- 0. The stamp must name the code that produced the numbers ------------
dirty="$(git status --porcelain -- src tools tests scripts config)"
[ -z "$dirty" ] || fail "uncommitted code; commit first so the build stamp names it:
$dirty"
SHA="$(git rev-parse --short=12 HEAD)"
STAMP="CAVAL RINENG-D-26-20278 R2 | built $(date -u +%Y-%m-%dT%H:%MZ) | code $(git rev-parse --abbrev-ref HEAD)@$SHA"
say "$STAMP"

# --- 1. Source gates -------------------------------------------------------
say "number coherence (strict) on all six documents"
for doc in main supplementary response_letter cover_letter highlights graphical_abstract; do
    # shellcheck disable=SC2086  # COHERENCE_ARGS is a list of flags
    python3 tools/check_coherence.py --strict --tex "$PAPER/$doc.tex" ${COHERENCE_ARGS:-} \
        > "$WORK/coherence_$doc.txt" 2>&1 || { cat "$WORK/coherence_$doc.txt"; fail "coherence: $doc"; }
done
say "test suite"
python3 -m pytest -q -p no:cacheprovider > "$WORK/pytest.txt" 2>&1 \
    || { tail -30 "$WORK/pytest.txt"; fail "tests"; }
say "  $(tail -1 "$WORK/pytest.txt")"

# --- 2. What the documents depend on, read from the TeX itself -------------
resolve() {  # resolve ROOT.tex... -> one path per line, relative to paper/
python3 - "$@" <<'PY'
import re, sys, pathlib
paper = pathlib.Path("paper")
want, queue, texts = set(), list(sys.argv[1:]), []
while queue:
    root = queue.pop()
    if root in want:
        continue
    want.add(root)
    text = re.sub(r"(?<!\\)%.*", "", (paper / root).read_text())  # commented inputs are not deps
    texts.append(text)
    for name in re.findall(r"\\input\{([^}]+)\}", text):
        queue.append(name if name.endswith(".tex") else name + ".tex")
for text in texts:
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        for ext in ("", ".pdf", ".png", ".jpg"):
            if (paper / (name + ext)).is_file():
                want.add(name + ext)
                break
        else:
            raise SystemExit(f"MISSING FIGURE: {name}")
    for bibs in re.findall(r"\\bibliography\{([^}]+)\}", text):
        want.update(b.strip() + ".bib" for b in bibs.split(","))
missing = sorted(w for w in want if not (paper / w).is_file())
if missing:
    raise SystemExit("MISSING: " + ", ".join(missing))
print("\n".join(sorted(want)))
PY
}
MS_DEPS="$(resolve main.tex supplementary.tex)" || fail "manuscript dependencies"
ALL_DEPS="$(resolve main.tex supplementary.tex response_letter.tex cover_letter.tex \
                    highlights.tex graphical_abstract.tex)" || fail "letter dependencies"
say "$(echo "$MS_DEPS" | wc -l | tr -d ' ') manuscript sources, $(echo "$ALL_DEPS" | wc -l | tr -d ' ') in all"

# Figures must come from the last make_figures run: a paper/ figure that differs
# from its figures/ twin was not regenerated.
for f in $(echo "$ALL_DEPS" | grep '^fig[0-9].*\.png$'); do
    [ -e "figures/$f" ] || fail "no figures/$f: run python3 -u src/figures/make_figures.py"
    cmp -s "$PAPER/$f" "figures/$f" || fail "stale figure $PAPER/$f differs from figures/$f"
done

stage() {  # stage DEST <<< "deps"
    while IFS= read -r dep; do
        [ -n "$dep" ] || continue
        mkdir -p "$1/$(dirname "$dep")"
        cp "$PAPER/$dep" "$1/$dep"
    done
}

# --- 3. Compile every document in an empty directory, then gate it ---------
mkdir -p "$BUILD" "$KIT"
stage "$BUILD" <<< "$ALL_DEPS"
# The graphical abstract compiles first: main.tex embeds graphical_abstract.pdf,
# and the copy staged from paper/ can predate graphical_abstract.tex.
for doc in graphical_abstract main supplementary response_letter cover_letter highlights; do
    (cd "$BUILD" && latexmk -pdf -interaction=nonstopmode -halt-on-error "$doc.tex" \
        > "$WORK/$doc.build.txt" 2>&1) || { tail -20 "$WORK/$doc.build.txt"; fail "$doc does not compile"; }
    pages=""
    case "$doc" in cover_letter|highlights|graphical_abstract) pages="--pages 1" ;; esac
    # shellcheck disable=SC2086
    python3 tools/kit_gates.py "$BUILD/$doc" $pages || fail "$doc fails the ship gates"
    say "  $doc.pdf: $(pdfinfo "$BUILD/$doc.pdf" | awk '/^Pages/{print $2}') pages, gates pass"
done

# Elsevier: 3 to 5 highlights of at most 85 characters, in an editable file.
python3 - "$BUILD/highlights.pdf" "$WORK/highlights.md" <<'PY' || fail "highlights"
import re, subprocess, sys
layout = subprocess.run(["pdftotext", "-layout", sys.argv[1], "-"], capture_output=True, text=True, check=True).stdout
# pdftotext drops a hyphen at a line end, so a highlight that breaks there
# would reach the .docx misspelt; highlights.tex forbids such breaks.
if any(line.rstrip().endswith("-") for line in layout.splitlines()):
    raise SystemExit("a highlight breaks at a hyphen; its text would be extracted wrongly")
text = subprocess.run(["pdftotext", sys.argv[1], "-"], capture_output=True, text=True, check=True).stdout
items = [re.sub(r"\s+", " ", i).strip() for i in text.split("\u2022")[1:]]
bad = [i for i in items if len(i) > 85]
if not 3 <= len(items) <= 5 or bad:
    raise SystemExit(f"{len(items)} highlights; over 85 characters: {bad}")
open(sys.argv[2], "w").write("".join(f"- {i}\n" for i in items))
print("\n".join(f"  {len(i):2d}  {i}" for i in items))
PY
pandoc "$WORK/highlights.md" -o "$KIT/05_highlights.docx" || fail "pandoc highlights"

# --- 4. Marked-up manuscript against the reviewed version ------------------
say "latexdiff against the reviewed version"
cp "$REVIEWED" "$BUILD/reviewed_main.tex"
# Tables, figures and algorithms are taken from the new version unmarked:
# latexdiff's markup inside tabular rows breaks the alignment.
(cd "$BUILD" && latexdiff --type=UNDERLINE --math-markup=whole \
    --config="PICTUREENV=(?:picture|DIFnomarkup|table|sidewaystable|tabular|tabularx|algorithm|algorithmic|tikzpicture)[\w\d*@]*" \
    reviewed_main.tex main.tex > main_marked.tex 2> "$WORK/latexdiff.err") || fail "latexdiff"
(cd "$BUILD" && latexmk -pdf -interaction=nonstopmode main_marked.tex > "$WORK/marked.build.txt" 2>&1)
[ -f "$BUILD/main_marked.pdf" ] || fail "marked-up manuscript does not compile"
! grep -q '^! ' "$BUILD/main_marked.log" || fail "TeX errors in the marked-up manuscript"
pdffonts "$BUILD/main_marked.pdf" | grep -q 'Type 3' && fail "Type 3 font in the marked-up manuscript"
# Struck-out text may cite references and labels the revision removed; anything
# else unresolved is a real error.
python3 - "$BUILD/main_marked.log" "$BUILD/main.tex" <<'PY' || fail "marked-up manuscript"
import re, sys
log, new = (open(p, errors="replace").read() for p in sys.argv[1:])
undefined = set(re.findall(r"(?:Reference|Citation) [`'](.+?)' on page \d+ undefined", log))
live = set(re.findall(r"\\label\{([^}]+)\}", new))
for group in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}", new):
    live.update(k.strip() for k in group.split(","))
still_used = sorted(undefined & live)
if still_used:
    raise SystemExit(f"unresolved in the marked-up manuscript but used by the revision: {still_used}")
print(f"  {len(undefined)} unresolved names, all in deleted text: {sorted(undefined)}")
PY

# --- 5. LaTeX source of the manuscript, with its compiled bibliographies ---
SRC="$WORK/source"; mkdir -p "$SRC"
stage "$SRC" <<< "$MS_DEPS"
cp "$BUILD/main.bbl" "$BUILD/supplementary.bbl" "$SRC/"
if [ -e "$SRC/graphical_abstract.pdf" ]; then
    cp "$BUILD/graphical_abstract.pdf" "$SRC/graphical_abstract.pdf"
fi
(cd "$SRC" && zip -q -X -r "$KIT/08_latex_source.zip" .) || fail "source zip"

# --- 6. Assemble, stamp, describe -----------------------------------------
cp "$BUILD/cover_letter.pdf"       "$KIT/01_cover_letter.pdf"
cp "$BUILD/response_letter.pdf"    "$KIT/02_response_to_reviewers.pdf"
cp "$BUILD/main.pdf"               "$KIT/03_manuscript_clean.pdf"
cp "$BUILD/main_marked.pdf"        "$KIT/04_manuscript_changes_marked.pdf"
cp "$BUILD/graphical_abstract.pdf" "$KIT/06_graphical_abstract.pdf"
cp "$BUILD/supplementary.pdf"      "$KIT/07_supplementary_material.pdf"
for pdf in "$KIT"/*.pdf; do
    exiftool -q -overwrite_original -Subject="$STAMP" "$pdf" || fail "stamping $pdf"
    [ "$(exiftool -s3 -Subject "$pdf")" = "$STAMP" ] || fail "stamp not readable in $pdf"
done
pages() { pdfinfo "$KIT/$1" | awk '/^Pages/{print $2}'; }
cat > "$KIT/00_READ_FIRST.txt" <<EOF
CAVAL revised manuscript: RINENG-D-26-20278, revision for the Elsevier transfer
$STAMP

Upload these files and no others. Every earlier zip is superseded, in particular
CAVAL_RiE_submission.zip of 17 September 2026, which was an intermediate build.
Each PDF's document properties (Subject) carry the stamp above.

File                                 Item in Editorial Manager     Pages
01_cover_letter.pdf                  Cover letter                  $(pages 01_cover_letter.pdf)
02_response_to_reviewers.pdf         Response to reviewers         $(pages 02_response_to_reviewers.pdf)
03_manuscript_clean.pdf              Revised manuscript (clean)    $(pages 03_manuscript_clean.pdf)
04_manuscript_changes_marked.pdf     Revised manuscript, changes marked against the reviewed version   $(pages 04_manuscript_changes_marked.pdf)
05_highlights.docx                   Highlights
06_graphical_abstract.pdf            Graphical abstract            $(pages 06_graphical_abstract.pdf)
07_supplementary_material.pdf        Supplementary material        $(pages 07_supplementary_material.pdf)
08_latex_source.zip                  LaTeX source files (manuscript and supplement; compile main.tex and supplementary.tex with pdflatex + bibtex)

Item names differ slightly between journals; choose the closest one. The marked
copy shows text changes; tables and figures in it are the revised ones, unmarked.

SHA-256 of each file is in SHA256SUMS.txt.
EOF
(cd "$KIT" && shasum -a 256 0*.pdf 0*.docx 0*.zip 00_READ_FIRST.txt > SHA256SUMS.txt)

# --- 7. One upload zip -----------------------------------------------------
mkdir -p "$ARCHIVE"
for old in "$OUT"/CAVAL_RINENG_R2_upload_*.zip; do
    [ -e "$old" ] || continue
    dest="$ARCHIVE/$(basename "$old" .zip)_superseded_$(date +%H%M%S).zip"
    mv "$old" "$dest" && rm -f "$old.sha256" && say "archived $(basename "$old") -> $dest"
done
others="$(find paper/submission -name '*.zip' -not -path "$ARCHIVE/*" -not -path "$OUT/reviewed_version/*")"
[ -z "$others" ] || fail "other zips under paper/submission (archive them): $others"
(cd "$KIT" && zip -q -X -r "$HOME/ML_Paper/$ZIP" .) || fail "upload zip"
(cd "$OUT" && shasum -a 256 "$(basename "$ZIP")" > "$(basename "$ZIP").sha256")

# --- 8. Prove the zip is what it claims ------------------------------------
say "verifying $(basename "$ZIP") from a clean extraction"
X="$WORK/x"; mkdir -p "$X"; unzip -q "$ZIP" -d "$X"
(cd "$X" && shasum -a 256 -c --quiet SHA256SUMS.txt) || fail "member checksums"
expected="00_READ_FIRST.txt 01_cover_letter.pdf 02_response_to_reviewers.pdf 03_manuscript_clean.pdf 04_manuscript_changes_marked.pdf 05_highlights.docx 06_graphical_abstract.pdf 07_supplementary_material.pdf 08_latex_source.zip SHA256SUMS.txt"
[ "$(cd "$X" && find . -type f | sed 's|^\./||' | sort | tr '\n' ' ' | sed 's/ $//')" = "$expected" ] \
    || fail "unexpected zip contents: $(cd "$X" && find . -type f | sort | tr '\n' ' ')"
pandoc "$X/05_highlights.docx" -t plain --wrap=none | grep -c . | grep -qx "$(grep -c . "$WORK/highlights.md")" \
    || fail "highlights.docx does not hold the highlights"
Y="$WORK/y"; mkdir -p "$Y"; unzip -q "$X/08_latex_source.zip" -d "$Y"
for pair in main:03_manuscript_clean supplementary:07_supplementary_material; do
    doc="${pair%%:*}"; shipped="$X/${pair#*:}.pdf"
    (cd "$Y" && latexmk -pdf -interaction=nonstopmode -halt-on-error "$doc.tex" > /dev/null 2>&1) \
        || fail "$doc does not rebuild from 08_latex_source.zip"
    python3 tools/kit_gates.py "$Y/$doc" || fail "$doc rebuilt from the source zip fails the gates"
    cmp -s <(pdftotext "$Y/$doc.pdf" -) <(pdftotext "$shipped" -) \
        || fail "$doc rebuilt from the source zip differs in text from the shipped PDF"
    say "  $doc rebuilds from the source zip, text identical to the shipped PDF"
done

say "upload zip: $ZIP"
echo "  $(cat "$ZIP.sha256")"
echo "  $(du -h "$ZIP" | cut -f1), $(unzip -l "$ZIP" | tail -1 | awk '{print $2}') files"
sed -n '/^File/,/^08/p' "$X/00_READ_FIRST.txt"
say "DONE"
