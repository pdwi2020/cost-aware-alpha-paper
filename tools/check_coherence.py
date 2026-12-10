#!/usr/bin/env python3
"""
tools/check_coherence.py — Numeric coherence checker for the manuscript.

Scans the body of paper/main.tex for numeric tokens and reports any that do
NOT appear in results/manifest/manifest.json. Digits that are not quantities
(citation keys, labels, URLs, "S&P 500") are not tokens, and numbers typed on
purpose (spec parameters, figures quoted from cited studies, software versions,
values of earlier versions reported as history) are listed in ``TYPED_OK`` with
the reason; under --strict anything else unmatched is an error.

Usage:
    python3 tools/check_coherence.py
    python3 tools/check_coherence.py --tex paper/main.tex
    python3 tools/check_coherence.py --strict          # exit 1 if unmatched
    python3 tools/check_coherence.py --show 20         # show first 20 unmatched

Beyond the loose token scan, a set of *headline assertions* cross-checks the
manuscript's FDR summary-table counts (BH-IC and TA-FDR rejections for each
track, plus the /N feature-set denominator) against the authoritative
manifest values. A mismatch there is a genuine contradiction and exits 2,
independent of --strict. This catches manifest-vs-manuscript drift (e.g. a
cross-universe run overwriting the primary FDR counts) that loose token
matching cannot — a wrong number still "matches" if it appears anywhere else.

Exit codes:
    0 — all headline assertions pass (and no unmatched numbers under --strict)
    1 — unmatched numbers found (only with --strict)
    2 — a headline assertion FAILED: the manuscript contradicts the manifest
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEX = ROOT / "paper" / "main.tex"
DEFAULT_MANIFEST = ROOT / "results" / "manifest" / "manifest.json"

# Numeric token pattern: integers and decimals (with optional leading minus/plus)
# Excludes pure year patterns like 2010, 2024 to reduce noise (configurable below)
NUMERIC_RE = re.compile(
    r"""
    (?<![A-Za-z\\\d.])       # starts a number: no letter, backslash, digit or . before
    ([+-]?                    # optional sign
     (?:
       \d{1,3}(?:,\d{3})+    # comma-formatted: 1,234,567
       |\d+\.\d+             # decimal: 3.14, 0.357
       |\d{1,9}              # plain integer (up to 9 digits to skip LaTeX IDs)
     )
    )
    (?!\.?\d|[A-Za-z_%])     # whole numbers only (not 1.8 of 1.85cm); no letter, % or _ after
    """,
    re.VERBOSE,
)

# Year pattern — commonly skipped as they appear in data ranges, citations, etc.
YEAR_RE = re.compile(r"^(19|20)\d{2}$")

# LaTeX comment lines to skip
COMMENT_RE = re.compile(r"^\s*%")

# Very small or large integers that are structural LaTeX (e.g. line numbers,
# references) — tune SKIP_INTEGERS to control noise
SKIP_INTEGERS: set[str] = set()  # could add {"0","1","2"} to suppress trivially

# Only the document body is scanned: the preamble holds colour specs and
# package options, not results.
BEGIN_DOCUMENT_RE = re.compile(r"\\begin\{document\}")

# Markup whose digits are not quantities: citation keys (bh1995), labels and
# references, URLs and ORCID iDs, and the index name S&P 500.
NON_QUANTITY_RE = re.compile(
    r"\\(?:cite[tp]?|citealp|label|ref|eqref|url|ead(?:\[[^\]]*\])?)\{[^}]*\}"
    r"|S\\&P[\s~\\,\-]*500"
)

# Numbers typed into the text on purpose, so not results to take from the
# manifest, per file (keyed by the .tex stem): (pattern the line must contain,
# tokens it covers or None for every token on the line, reason). Keep each
# pattern specific to its sentence: an entry that no longer matches any line is
# reported as stale.
TypedOk = list[tuple[str, "set[str] | None", str]]
TYPED_OK_MAIN: TypedOk = [
    # identifiers
    (r"Vellore~632014", {"632014"}, "postal code"),
    # design parameters fixed by the specification
    (r"\$?60\$?[- ~]configuration|spans 60 configurations", {"60"},
     "size of the cost grid (5 half-spreads x 4 impact x 3 rebalancing frequencies)"),
    (r"2m=60|family of 60 hypotheses|\$60\$ feature-track", {"60"},
     "feature x regime family: 2 regimes x 30 features"),
    (r"\$?80\\%\$? power|and 80\\% at \$\\TafdrPower", {"80"},
     "power level of the minimum-detectable-Sharpe design"),
    (r"z_\{0\.975\}", {"0.975"}, "normal quantile of a two-sided 5% test"),
    (r"12\{,\}870", {"12", "870"}, "CSCV splits, C(16,8)"),
    (r"63-day", {"63"}, "feature horizon"),
    (r"MLP \(64--32", {"64", "-32"}, "MLP hidden-layer widths"),
    (r"500\{,\}000\$? training rows", {"500"}, "cap on training rows"),
    (r"B=1000", {"1000"}, "bootstrap resamples for the IS confidence interval"),
    (r"as deployed \(\$q=0\.10\$, 500", {"500"},
     "worlds per power-study cell (N_WORLDS, run_ta_fdr_power.py)"),
    (r"hard-to-borrow tier at \$300\\bps\$", {"300", "500"}, "borrow-fee tiers"),
    (r"below \$-30\\%\$", {"-30"}, "distress filter threshold"),
    (r"windows \$5/20\$, \$10/50\$", None, "moving-average windows of the SMA/EMA baselines"),
    (r"settings \$\(12,26,9\)\$|^\$\(19,39,9\)\$\)", None,
     "MACD settings and momentum lags of the technical baselines"),
    (r"\(132, 66 and 22 out-of-sample", {"132", "66", "22"},
     "walk-forward windows: 132 months / W for W = 1, 2, 6"),
    (r"\\pm ?50\\%|>\\!50\\%|return at 50\\%", {"50"}, "Screen 0 winsorisation bound"),
    (r"\(\$M=162\$\)", {"162"}, "PBO configurations with the cost model searched: 54 x 3"),
    (r"minimum of 50 boosting iterations", {"50"}, "LightGBM early-stopping floor"),
    (r"reaches 50\\% power", {"50"}, "power level quoted from the power study"),
    (r"\(the base case\), \$0\.142\$|to \$1\.00\$, the range of square-root"
     r"|at \$\\eta=1\.00\$", {"0.10", "0.142", "0.30", "0.50", "1.00"},
     "impact-coefficient grid"),
    (r"^\$0\.75\$[.,]|reported at \$0\.3\$ and", {"0.75", "0.3"},
     "sensitivity values of the threshold SR*"),
    (r"H_m \\approx 3\.99|\$4\.0\\times\$ more conservative", {"3.99", "4.0"},
     "harmonic number H_30 and the BHY/BH ratio it implies"),
    (r"completes in \$\\approx\\!50\$", {"50"}, "measured runtime"),
    (r"COVID-19", {"19"}, "name of the pandemic"),
    (r"Sharpe of~\$\+1\.5\$ gross|Sharpe~\$-0\.5\$ net after", {"+1.5", "-0.5"},
     "illustrative example in the introduction"),
    (r"\$500\$K for", {"500"}, "0.5% of a $100M book, worked arithmetic"),
    (r"Russell~3000", {"3000"}, "index name"),
    # figures quoted from cited studies
    (r"452~published|replicate 452 factors", {"452", "65"}, "Hou et al. (2020)"),
    (r"\\textbf\{65\\%\}", {"65"}, "Hou et al. (2020)"),
    (r"1\.96\$; at a multiple-testing hurdle of \$2\.78", {"1.96", "2.78"},
     "Hou et al. (2020) hurdles"),
    (r"\\textbf\{82\\%\}", {"82", "316"}, "Hou et al. (2020); Harvey et al. (2016)"),
    (r"97~predictors", {"97"}, "McLean and Pontiff (2016)"),
    (r"\\textbf\{58\\%\}", {"58"}, "McLean and Pontiff (2016)"),
    (r"\$>900\$ firm", {"900"}, "characteristics count of the cited study"),
    # values of earlier versions, reported as history
    (r"81\.28", {"81.28", "82.10"}, "post-market print of the pre-fix panel (ACN)"),
    (r"615\\,000 binary contracts", {"615"}, "screened-out candidate feature set"),
    (r"9\.09", {"9.09"}, "weight cap breach of the original implementation"),
    (r"\\\$0\.0135 on 2023-09-28", {"0.0135"},
     "CPWR wrong-company series of the pre-audit panel, quoted as history"),
    (r"window as \$\+0\.666\$", {"+0.666"}, "value of an earlier version, quoted as history"),
    (r"\+0\.357", {"+0.357"}, "Track B net Sharpe of the original manuscript"),
    (r"161 of 167 days", {"161"}, "frozen-position defect of the first forward run"),
    (r"-0\.263", {"-0.263"}, "frozen-position defect of the first forward run"),
    (r"70\.5~bps", {"70.5"}, "post-market basis error of the first forward run"),
    (r"full-universe~\$-0\.58\$", {"-0.58"}, "full-universe result of an earlier version"),
]
TYPED_OK_SUPPLEMENTARY: TypedOk = [
    (r"cov\}-90\\%", {"90", "-90"}, "nominal conformal coverage"),
    (r"2m ?= ?60|family of 60 hypotheses", {"60"},
     "feature x regime family: 2 regimes x 30 features"),
    (r"60-configuration sweep", {"60"},
     "size of the cost grid (5 half-spreads x 4 impact x 3 rebalancing frequencies)"),
    (r"C_\{t-63\}|63-day", {"63", "-63"}, "feature horizon"),
    (r"200~rounds", {"200"}, "boosting rounds"),
    (r"minimum 50~rounds", {"50"}, "LightGBM early-stopping floor"),
    (r"d_\{\\text\{hidden\}\}=64|batch 64", {"64"},
     "abandoned knockoff (CAK) generator settings, reported as history"),
    (r"num\\_leaves", {"63"}, "LightGBM grid"),
    (r"10 known-null Gaussian features, 200 simulations|CAK procedure 200 times"
     r"|in all 200 runs", {"10", "200", "0.08"},
     "abandoned knockoff (CAK) extension, reported as history"),
]
# The letter summarises each reviewer point, quoting values of the version they
# reviewed; the responses carry the current values as macros.
TYPED_OK_RESPONSE_LETTER: TypedOk = [
    (r"RINENG-D-26-20278", None, "manuscript number"),
    (r"\$t\$-statistic of \$-40\$|implies about \$-20\.6\$", {"-40", "-20.6"},
     "reviewed version, quoted in the point"),
    (r"Three ticker counts \(661, 706, 851\)|The 661 belonged", {"661"},
     "reviewed version, quoted in the point"),
    (r"0\.458", {"0.458"}, "PBO of the reviewed version"),
    (r"4--32 bps of modelled impact", {"-32"}, "reviewed version, quoted in the point"),
    (r"z_\{0\.975\}", {"0.975"}, "normal quantile of a two-sided 5% test"),
    (r"12,870|12\{,\}870", {"12,870", "12", "870"}, "CSCV splits, C(16,8)"),
    (r"\(132, 66 and 22 out-of-sample", {"132", "66", "22"},
     "walk-forward windows: 132 months / W for W = 1, 2, 6"),
    (r"186 of the 824 panel tickers|which left 186 tickers", {"186", "824"},
     "price-reconstruction error of the reviewed version"),
    (r"not about 1\.5|``about 1\.5''", {"1.5"}, "reviewed version, quoted in the point"),
    (r"25\.6\\%|39\.2\\%|35\.0\\%", {"25.6", "39.2", "35.0"},
     "survivorship figures of the reviewed version, quoted in the point"),
    (r"reviewer's \$0\.849\$", {"0.849"}, "p-value the reviewer computed"),
    (r"^50\\% power at a true net Sharpe", {"50"}, "power level quoted from the power study"),
    (r"\(\$\\eta=1\.00\$\)", {"1.00"}, "top of the impact-coefficient grid"),
    (r"lags of 1--30 days", {"-30"}, "lag-stack lengths of the lag study"),
    (r"over 500 simulated worlds", {"500"},
     "worlds per power-study cell (N_WORLDS, run_ta_fdr_power.py)"),
    (r"PowerFiveZeroBh\$ and 80\\% at", {"80"},
     "power level of the minimum-detectable-Sharpe design"),
]
TYPED_OK: dict[str, TypedOk] = {"main": TYPED_OK_MAIN,
                                "supplementary": TYPED_OK_SUPPLEMENTARY,
                                "response_letter": TYPED_OK_RESPONSE_LETTER,
                                "cover_letter": [(r"RINENG-D-26-20278", None, "manuscript number")],
                                "highlights": [(r"60-configuration cost grid", {"60"},
                                                "size of the cost grid")],
                                "graphical_abstract": [(r"Winsorise \$\\pm\$50\\%", {"50"},
                                                        "Screen 0 winsorisation bound")]}


def typed_ok_reason(line: str, token: str, entries: TypedOk = TYPED_OK_MAIN) -> str | None:
    """The reason in ``entries`` covering ``token`` on ``line``, if any."""
    for pattern, tokens, reason in entries:
        if (tokens is None or token in tokens) and re.search(pattern, line):
            return reason
    return None


def _scalar(entry):
    """The numeric value of a manifest entry, or None (booleans are not numbers)."""
    v = entry.get("value") if isinstance(entry, dict) else entry
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v


def load_manifest_index(manifest_path: Path) -> dict[str, list[tuple[str, str]]]:
    """Normalised value -> [(key, timestamp)] of every manifest key that prints as it.

    A float is indexed at full precision and rounded to 0-4 decimals, so a
    token typed to any of those precisions finds the key it was taken from.
    """
    index: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, entry in load_manifest_raw(manifest_path).items():
        stamp = entry.get("timestamp", "") if isinstance(entry, dict) else ""
        raw = entry.get("value") if isinstance(entry, dict) else entry
        if isinstance(raw, list):
            values = [x for x in raw if isinstance(x, (int, float)) and not isinstance(x, bool)]
        else:
            values = [v for v in (_scalar(entry),) if v is not None]
        for v in values:
            norms = {_normalise_number(str(v))}
            if isinstance(v, float):
                norms |= {_normalise_number(f"{v:.{prec}f}") for prec in range(5)}
            for norm in norms:
                index[norm].append((key, stamp))
    return index


def load_manifest_values(manifest_path: Path) -> set[str]:
    """Extract all numeric values from the manifest as normalised strings."""
    return set(load_manifest_index(manifest_path))


def _normalise_number(s: str) -> str:
    """Normalise a numeric string for comparison (remove commas, leading zeros)."""
    s = s.strip().lstrip("+")
    s = s.replace(",", "")
    # Convert to float and back to remove trailing zeros for consistent comparison
    try:
        f = float(s)
        # Keep reasonable precision
        return f"{f:.6g}"
    except ValueError:
        return s


def extract_tex_numbers(tex_path: Path) -> list[tuple[int, str, str, str]]:
    """(line_number, raw_token, normalised, line) for each number in the body."""
    results: list[tuple[int, str, str, str]] = []
    with open(tex_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    start = next((i for i, line in enumerate(lines) if BEGIN_DOCUMENT_RE.search(line)), -1)
    for lineno, line in enumerate(lines[start + 1:], start=start + 2):
            # Skip comment lines
            if COMMENT_RE.match(line):
                continue
            # Remove inline comments (everything after unescaped %)
            line_no_comment = re.sub(r"(?<!\\)%.*$", "", line)
            line_no_comment = NON_QUANTITY_RE.sub(" ", line_no_comment)
            for m in NUMERIC_RE.finditer(line_no_comment):
                token = m.group(1)
                norm = _normalise_number(token)
                # Skip years
                if YEAR_RE.match(token.lstrip("+-")):
                    continue
                # Skip trivially small ints if configured
                if token in SKIP_INTEGERS:
                    continue
                results.append((lineno, token, norm, line.strip()))
    return results


# Keys written once and never re-run by design: the hash-gated forward test
# (scripts/run_forward_holdout.py). They are current however old they are.
FROZEN_PREFIXES = ("forward.",)


def _parse_stamp(stamp: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _decimals(token: str) -> int:
    t = token.replace(",", "")
    return len(t.split(".", 1)[1]) if "." in t else 0


def significant_digits(token: str) -> int:
    """Significant digits of a typed number ("0.0135" -> 3, "35.0" -> 3, "100" -> 1)."""
    t = token.replace(",", "").lstrip("+-")
    if "." in t:
        return len(t.replace(".", "").lstrip("0"))
    return len(t.strip("0"))


def moved_key(token: str, previous: dict, current: dict) -> str | None:
    """A key that printed as ``token`` in ``previous`` and prints differently now.

    A typed number that equalled a result of the previous run, where that result
    has since changed, is almost certainly that result left behind: the current
    manifest may still "back" it through some other key by coincidence.
    """
    try:
        shown = float(token.replace(",", "").lstrip("+"))
    except ValueError:
        return None
    d = _decimals(token)
    for key, entry in previous.items():
        old = _scalar(entry)
        if old is None or abs(round(old, d) - shown) > 1e-9:
            continue
        new = _scalar(current.get(key))
        if new is not None and abs(round(new, d) - shown) > 1e-9:
            return key
    return None


MOVED_MIN_DIGITS = 3  # below this, coincidences with unrelated keys swamp the signal


def classify_numbers(tex_numbers, entries: TypedOk, index: dict, *,
                     fresh_since: datetime | None = None,
                     previous: dict | None = None, current: dict | None = None) -> dict:
    """Sort each typed number into typed_ok / matched / unmatched, and flag suspects.

    TYPED_OK is consulted first: a deliberate number (a parameter, a citation's
    figure, a value from the reviewed version) stays typed on purpose even when
    some result happens to equal it. A manifest-backed number is a suspect when
    every key that backs it predates ``fresh_since`` (a result nobody re-ran),
    or when it equalled a ``previous``-run result that has since moved.
    """
    out = {"matched": [], "typed_ok": [], "unmatched": [], "stale_backed": [],
           "moved": [], "used_patterns": set()}
    for lineno, token, norm, line in tex_numbers:
        reason = typed_ok_reason(line, token, entries)
        if reason is not None:
            out["typed_ok"].append((lineno, token))
            out["used_patterns"].update(p for p, toks, _ in entries
                                        if (toks is None or token in toks) and re.search(p, line))
            continue
        keys = index.get(norm)
        if not keys:
            out["unmatched"].append((lineno, token))
            continue
        out["matched"].append((lineno, token))
        if fresh_since is not None:
            fresh = [k for k, stamp in keys if k.startswith(FROZEN_PREFIXES)
                     or ((s := _parse_stamp(stamp)) is not None and s >= fresh_since)]
            if not fresh:
                out["stale_backed"].append((lineno, token, keys[0][0]))
                continue
        if previous is not None and significant_digits(token) >= MOVED_MIN_DIGITS:
            key = moved_key(token, previous, current or {})
            if key is not None:
                out["moved"].append((lineno, token, key))
    return out


# ---------------------------------------------------------------------------
# Headline assertions — structured, semantic cross-checks that specific
# manuscript claims equal the authoritative manifest values.  Unlike the loose
# token scan above, a failure here is a genuine contradiction (e.g. the manifest
# says Track~A rejects 12 features but the paper's summary table shows a
# different number), so it ALWAYS forces a non-zero exit, regardless of
# --strict.  This guards against the manifest-vs-manuscript drift that loose
# token matching cannot catch (a wrong number still "matches" if it happens to
# appear somewhere else in the manifest).
# ---------------------------------------------------------------------------

def load_manifest_raw(manifest_path: Path) -> dict:
    """Load the manifest as its raw {key: entry} dict (empty if absent)."""
    if not manifest_path.exists():
        return {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _manifest_number(manifest: dict, key: str, subpath: str | None = None):
    """Return a numeric value from a manifest entry, or None if absent.

    Without ``subpath`` the entry's ``value`` field is returned; with a dotted
    ``subpath`` (e.g. ``"value.n_features"``) the nested field is returned.
    """
    entry = manifest.get(key)
    if entry is None:
        return None
    if subpath:
        node = entry
        for part in subpath.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node
    if isinstance(entry, dict):
        return entry.get("value")
    return entry


# Candidate manifest keys for the pre-registered feature-set size (the "/N"
# denominator in the FDR summary table). First match wins.
FEATURE_COUNT_KEYS = [
    ("ta_fdr.track_a.summary", "value.n_features"),
    ("features.final_list", "meta.n_features"),
]

# Each assertion: (label, manifest_key, subpath, anchor_regex).  The regex must
# capture the numerator as group 1 and (optionally) the denominator as group 2,
# on the SAME manuscript line as the label (no DOTALL — avoids cross-line false
# matches).
HEADLINE_ASSERTIONS = [
    ("BH-IC rejections (Track A)", "fdr.track_a.n_selected_bh", None,
     r"BH-IC rejections\s*\(Track~A\).*?(\d+)\s*/\s*(\d+)"),
    ("BH-IC rejections (Track B)", "fdr.track_b.n_selected_bh", None,
     r"BH-IC rejections\s*\(Track~B\).*?(\d+)\s*/\s*(\d+)"),
    ("TA-FDR rejections (Track A)", "tafdr.track_a.n_selected_bh", None,
     r"TA-FDR rejections\s*\(Track~A\).*?(\d+)\s*/\s*(\d+)"),
    ("TA-FDR rejections (Track B)", "tafdr.track_b.n_selected_bh", None,
     r"TA-FDR rejections\s*\(Track~B\).*?(\d+)\s*/\s*(\d+)"),
    # The regime rows of tab:regime_fdr were pinned here by regex. They now
    # print the generated macros (\FdrTrackARegimeCalmNSelectedBh, ...), which
    # hold the manifest value by construction, so the anchors are gone.
]


# Headline *magnitudes*, as opposed to the rejection counts above. These are
# what drifted between the Array submission and its tables: a Sharpe ratio
# quoted in three places, updated in one. Each entry is
# (label, manifest key, subpath, regex capturing the number, decimals).
# The manuscript value is compared to the manifest value rounded to the same
# number of decimals, so "-0.196" matches -0.19625805.
SCALAR_ASSERTIONS = [
    # Emptied for the revision. Every number these regexes read (the IS, 2025,
    # exploratory and forward Sharpe ratios, the ensemble IC, and the tab:rebal
    # and tab:funnel cells) is now printed through a macro or a generated table;
    # the aliases among them are checked by MACRO_BINDINGS below. Add a regex
    # here only for a number that must stay literal.
]


# Headline numbers the manuscript prints through a macro rather than as text.
# (label, macro used in the text, manifest key it must resolve to). The alias may
# go through paper/caval_macros.tex; the generated macro must hold the manifest's
# current value, formatted as tools/regenerate_numbers.py formats it.
MACRO_BINDINGS = (
    ("Walk-forward PBO (headline)", "PboWf",
     "pbo_selection_path.track_a.selection_path_54_wf.pbo"),
    ("Full-window PBO, 2013-2021", "PboFullWin",
     "pbo_selection_path.track_a.selection_path_54.pbo"),
    ("Full-window PBO, 2014-2021", "PboLike",
     "pbo_selection_path.track_a.fullis_2014_2021.pbo"),
    ("Cost-searched PBO", "PboPlusCosts",
     "pbo_selection_path.track_a.selection_path_plus_costs.pbo"),
    ("Deployed DSR at N=54", "DsrTableTrackANFiveFourDsr", "dsr_table.track_a.n54.dsr"),
    ("IS net Sharpe (weekly)", "ISnet", "backtest.track_a.is_net_sharpe_weekly"),
    ("Worked-example feature", "ExFeature", "anatomy.track_a.example_feature"),
    ("Ex-mega-cap exploratory net Sharpe", "ExMegaNet",
     "battery.excl_megacap.track_a.oos_net_sharpe"),
    ("Exploratory 2022-2024 net Sharpe", "ExplNet",
     "window.exploratory_2022_2024.track_a.net_sharpe"),
    ("Logistic Brier skill score", "CalibrationLogisticBssUncalibrated",
     "calibration.logistic.bss_uncalibrated"),
    ("IS gross Sharpe (weekly)", "ISgross", "backtest.track_a.is_gross_sharpe_weekly"),
    ("2025 validation net Sharpe", "ValNet", "window.locked_oos_2025.track_a.net_sharpe"),
    ("2025 validation Newey-West p", "ValP", "window.locked_oos_2025.track_a.net_sharpe_nw_p"),
    ("2025 validation CI lower", "ValCIlo",
     "window.locked_oos_2025.track_a.net_sharpe_ci95_lo"),
    ("2025 validation CI upper", "ValCIhi",
     "window.locked_oos_2025.track_a.net_sharpe_ci95_hi"),
    ("Test window net Sharpe", "TestNet", "forward.track_a.net_sharpe"),
    ("Test window days", "TestDays", "forward.track_a.n_days"),
    ("Ensemble IC (Track A)", "ModelsTrackAEnsembleIcMean", "models.track_a.ensemble_ic_mean"),
    ("Ablation: all features, SHAP, in sample", "AblAllShapIs",
     "ablation.track_a.all_shap.is.net_sr"),
    ("Ablation: deployed book, in sample", "AblBaseIs", "ablation.track_a.baseline.is.net_sr"),
)

_DEF = re.compile(r"\\(?:new|renew|provide)command\{\\([A-Za-z]+)\}\{(.*)\}\s*$")


def _definitions(text: str) -> dict[str, str]:
    """Macro name -> body of its LAST one-line definition in ``text``."""
    defs: dict[str, str] = {}
    for line in text.splitlines():
        m = _DEF.match(line.strip())
        if m:
            defs[m.group(1)] = m.group(2)
    return defs


def check_macro_bindings(tex_text: str, alias_text: str, generated_text: str,
                         manifest: dict) -> list[tuple[str, str, str]]:
    """Each bound macro is used, resolves to its manifest key, and is current."""
    sys.path.insert(0, str(ROOT))
    from tools.regenerate_numbers import format_value, sanitise_key

    aliases, generated = _definitions(alias_text), _definitions(generated_text)
    results: list[tuple[str, str, str]] = []
    for label, macro, key in MACRO_BINDINGS:
        if not re.search(r"\\" + macro + r"(?![A-Za-z])", tex_text):
            results.append((label, "WARN", f"\\{macro} is not used in the manuscript"))
            continue
        name, seen = macro, set()
        while name in aliases and name not in seen:
            seen.add(name)
            target = re.fullmatch(r"\\([A-Za-z]+)", aliases[name].strip())
            if not target:
                break
            name = target.group(1)
        want = sanitise_key(key)
        if name != want:
            results.append((label, "FAIL", f"\\{macro} resolves to \\{name}, not \\{want} ({key})"))
            continue
        entry = manifest.get(key)
        if entry is None:
            results.append((label, "WARN", f"manifest key '{key}' absent"))
            continue
        value = entry.get("value") if isinstance(entry, dict) else entry
        expected = format_value(value, key)
        shown = generated.get(want)
        if shown != expected:
            results.append((label, "FAIL", f"generated \\{want} is {shown!r}, manifest gives "
                                           f"{expected!r}; re-run tools/regenerate_numbers.py"))
        else:
            results.append((label, "PASS", f"\\{macro} -> {key} = {expected}"))
    return results


def check_scalar_assertions(
    tex_text: str, manifest: dict
) -> list[tuple[str, str, str]]:
    """Cross-check headline magnitudes in the manuscript against the manifest."""
    results: list[tuple[str, str, str]] = []
    for label, key, sub, pattern, decimals in SCALAR_ASSERTIONS:
        expected = _manifest_number(manifest, key, sub)
        if expected is None:
            results.append((label, "WARN", f"manifest key '{key}' absent"))
            continue
        m = re.search(pattern, tex_text)
        if not m:
            results.append((label, "WARN", "anchor not found in manuscript"))
            continue
        shown = float(m.group(1))
        target = round(float(expected), decimals)
        detail = f"manuscript shows {shown}, manifest says {target}"
        if abs(shown - target) > 10 ** (-decimals) / 2:
            results.append((label, "FAIL", detail))
        else:
            results.append((label, "PASS", detail))
    return results


def _feature_count(manifest: dict):
    for key, sub in FEATURE_COUNT_KEYS:
        v = _manifest_number(manifest, key, sub)
        if v is not None:
            return int(v)
    return None


def check_headline_assertions(
    tex_text: str, manifest: dict
) -> list[tuple[str, str, str]]:
    """Cross-check headline FDR counts in the manuscript against the manifest.

    Returns a list of ``(label, status, detail)`` where ``status`` is one of
    ``"PASS"``, ``"FAIL"`` (a real contradiction), or ``"WARN"`` (the manifest
    key or the manuscript anchor was not found, so the claim could not be
    checked — advisory, non-fatal).
    """
    results: list[tuple[str, str, str]] = []
    n_features = _feature_count(manifest)
    for assertion in HEADLINE_ASSERTIONS:
        # A fifth element "swapped" marks a row whose regex captures the
        # denominator first (the regime table prints "n features & rejected").
        label, key, sub, pattern = assertion[:4]
        swapped = len(assertion) > 4 and assertion[4] == "swapped"
        expected = _manifest_number(manifest, key, sub)
        if expected is None:
            results.append((label, "WARN", f"manifest key '{key}' absent"))
            continue
        expected = int(expected)
        m = re.search(pattern, tex_text)
        if not m:
            results.append((label, "WARN", "anchor not found in manuscript"))
            continue
        num_group, den_group = (2, 1) if swapped else (1, 2)
        shown_num = int(m.group(num_group))
        detail = f"manuscript shows {shown_num}, manifest says {expected}"
        if shown_num != expected:
            results.append((label, "FAIL", detail))
            continue
        if m.lastindex and m.lastindex >= 2 and n_features is not None:
            shown_den = int(m.group(den_group))
            if shown_den != n_features:
                results.append((
                    label, "FAIL",
                    f"{detail}; denominator {shown_den} != n_features {n_features}",
                ))
                continue
            detail += f"; denom {shown_den}=={n_features}"
        results.append((label, "PASS", detail))
    return results


TA_FDR_ROW = re.compile(
    r"\\texttt\{([A-Za-z0-9\\_]+)\}\s*&\s*\$(-?[0-9.]+)\$\s*&\s*"
    r"\$([0-9.]+)\$\s*&\s*\$([0-9.]+)\$\s*&",
)


def check_ta_fdr_table(tex_text: str, manifest_raw: dict) -> list:
    """Pin every printed cell of the TA-FDR table to the run that produced it.

    The counts alone were pinned before, and they are 0/30 under both the valid
    and the invalid null, so the table went on printing the superseded run's
    per-feature p-values through a clean check. Each cell is compared here.
    """
    results = []
    entry = manifest_raw.get("ta_fdr.track_a.per_feature")
    if entry is None:
        return [("TA-FDR per-feature table", "WARN",
                 "ta_fdr.track_a.per_feature missing from the manifest")]
    by_feature = {r["feature"]: r for r in entry.get("value", [])}

    rows = TA_FDR_ROW.findall(tex_text)
    if not rows:
        return [("TA-FDR per-feature table", "WARN",
                 "no table rows matched; has the table format changed?")]

    for raw_name, mean_net, p_net, p_gross in rows:
        feature = raw_name.replace("\\_", "_")
        src = by_feature.get(feature)
        if src is None:
            continue  # a row from some other table that happens to match
        checks = (
            ("mean net (bps)", float(mean_net), src["mean_net"] * 1e4, 3),
            ("p_net", float(p_net), src["p_net"], 3),
            ("p_blind", float(p_gross), src["p_gross"], 3),
        )
        for what, shown, actual, decimals in checks:
            if round(shown, decimals) == round(actual, decimals):
                results.append((f"tab:ta_fdr {feature} {what}", "PASS",
                                f"manuscript shows {shown}, run says "
                                f"{round(actual, decimals)}"))
            else:
                results.append((f"tab:ta_fdr {feature} {what}", "FAIL",
                                f"manuscript shows {shown}, run says "
                                f"{round(actual, decimals)}"))
    return results


def read_tex_with_inputs(path: Path) -> str:
    """Return the manuscript with its \\input files spliced in.

    Assertions anchor on table rows, and the generated tables live in their own
    files. Reading main.tex alone left every generated table unguarded, which
    is how Table 6 kept printing a superseded vintage's p-values while the
    checker reported a clean run.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    for name in re.findall(r"^\s*\\input\{([^}]+)\}", text, flags=re.M):
        child = path.parent / (name if name.endswith(".tex") else name + ".tex")
        if child.exists():
            text += "\n% ---- spliced from " + child.name + " ----\n"
            text += child.read_text(encoding="utf-8", errors="replace")
    return text


GENERATED_TEX = [
    "tab_ta_fdr.tex", "tab_rebal.tex", "tab_oos.tex",
    "tab_capacity.tex", "tab_baselines.tex", "tab_search_adjusted.tex",
    "generated_numbers.tex", "ta_fdr_macros.tex", "search_adjusted_macros.tex",
]


def check_generated_freshness(tex_path: Path, manifest_path: Path) -> list:
    """Fail if a generated artefact predates the manifest it renders.

    Converting the hand-typed tables into generated ones removed the drift that
    the value assertions used to catch, and with it the assertions themselves,
    which now match nothing. The risk that remains is different: a re-run
    updates the manifest and nobody regenerates the tables, so the paper
    silently renders the previous vintage. That is what this checks.
    """
    results = []
    if not manifest_path.exists():
        return [("generated artefacts", "WARN", "no manifest to compare against")]
    m_mtime = manifest_path.stat().st_mtime
    for name in GENERATED_TEX:
        f = tex_path.parent / name
        if not f.exists():
            results.append((f"generated {name}", "WARN", "not present"))
            continue
        if f.stat().st_mtime >= m_mtime:
            results.append((f"generated {name}", "PASS", "newer than the manifest"))
        else:
            age = (m_mtime - f.stat().st_mtime) / 60.0
            results.append((f"generated {name}", "FAIL",
                            f"{age:.0f} min older than the manifest; "
                            f"re-run its generator"))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check numeric coherence between manuscript and manifest."
    )
    parser.add_argument(
        "--tex",
        type=Path,
        default=DEFAULT_TEX,
        help=f"Path to the LaTeX manuscript (default: {DEFAULT_TEX})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to manifest.json (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any unmatched numbers are found.",
    )
    parser.add_argument(
        "--fresh-since",
        type=_parse_stamp,
        default=None,
        help="ISO time the final run started; a number backed only by older keys is "
             "reported (and fails --strict). forward.* keys are exempt.",
    )
    parser.add_argument(
        "--previous-manifest",
        type=Path,
        default=None,
        help="Manifest of the previous run; a number of 3+ significant digits that "
             "equalled one of its results, since changed, is reported (and fails --strict).",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=30,
        help="Maximum number of unmatched entries to display (default: 30).",
    )
    args = parser.parse_args()

    if not args.tex.exists():
        print(f"[ERROR] TeX file not found: {args.tex}", file=sys.stderr)
        return 1

    index = load_manifest_index(args.manifest)
    manifest_values = set(index)
    tex_numbers = extract_tex_numbers(args.tex)
    total = len(tex_numbers)
    entries = TYPED_OK.get(args.tex.stem, [])
    previous = load_manifest_raw(args.previous_manifest) if args.previous_manifest else None
    found = classify_numbers(tex_numbers, entries, index, fresh_since=args.fresh_since,
                             previous=previous,
                             current=load_manifest_raw(args.manifest) if previous else None)
    matched, typed_ok, unmatched = found["matched"], found["typed_ok"], found["unmatched"]
    suspects = found["stale_backed"] + found["moved"]
    stale = [p for p, _, _ in entries if p not in found["used_patterns"]]

    n_matched = len(matched)
    n_unmatched = len(unmatched)
    pct_matched = (100.0 * n_matched / total) if total > 0 else 0.0

    print("=" * 60)
    print("CAVAL Numeric Coherence Report")
    print("=" * 60)
    print(f"  Manuscript:        {args.tex}")
    print(f"  Manifest:          {args.manifest}")
    print(f"  Manifest entries:  {len(manifest_values)}")
    print(f"  Total tex numbers: {total}")
    print(f"  Manifest-backed:   {n_matched} ({pct_matched:.1f}%)")
    print(f"  Typed on purpose:  {len(typed_ok)} (TYPED_OK: parameters, citations, history)")
    print(f"  Hand-entered:      {n_unmatched}")
    print("=" * 60)

    if unmatched:
        show_n = min(args.show, n_unmatched)
        print(f"\nFirst {show_n} unmatched numbers (hand-entered):")
        print(f"  {'Line':>6}  {'Token':<20}")
        print(f"  {'----':>6}  {'-----':<20}")
        for lineno, token in unmatched[:show_n]:
            print(f"  {lineno:>6}  {token:<20}")
        if n_unmatched > show_n:
            print(f"  ... and {n_unmatched - show_n} more (use --show N to see more)")
    else:
        print("\nAll numbers in manuscript are manifest-backed. Excellent!")

    if found["stale_backed"]:
        print(f"\n{len(found['stale_backed'])} number(s) backed only by keys older than "
              f"--fresh-since (a result that was not re-run?):")
        for lineno, token, key in found["stale_backed"]:
            print(f"  {lineno:>6}  {token:<12} e.g. {key}")
    if found["moved"]:
        print(f"\n{len(found['moved'])} number(s) equal to a previous-run result that has "
              f"since changed (a value left behind?):")
        for lineno, token, key in found["moved"]:
            print(f"  {lineno:>6}  {token:<12} was {key}")

    if stale:
        print(f"\n{len(stale)} TYPED_OK pattern(s) match no number in the text (stale):")
        for p in stale:
            print(f"  {p}")

    print()
    print(f"[SUMMARY] {n_matched}/{total} numbers are manifest-backed, "
          f"{len(typed_ok)} typed on purpose; {n_unmatched} are hand-entered.")

    # --- Headline assertion cross-checks (hard guard against manifest drift) ---
    manifest_raw = load_manifest_raw(args.manifest)
    tex_text = read_tex_with_inputs(args.tex)
    assertions = (check_headline_assertions(tex_text, manifest_raw)
                  + check_scalar_assertions(tex_text, manifest_raw)
                  + check_macro_bindings(
                      tex_text,
                      (args.tex.parent / "caval_macros.tex").read_text(),
                      (args.tex.parent / "generated_numbers.tex").read_text(),
                      manifest_raw)
                  + check_ta_fdr_table(tex_text, manifest_raw)
                  + check_generated_freshness(args.tex, args.manifest))
    n_fail = sum(1 for _, s, _ in assertions if s == "FAIL")
    n_warn = sum(1 for _, s, _ in assertions if s == "WARN")

    print()
    print("=" * 60)
    print("Headline assertions (manuscript vs manifest)")
    print("=" * 60)
    marks = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN"}
    for label, status, detail in assertions:
        print(f"  [{marks[status]}] {label}: {detail}")
    if n_fail:
        print(f"\n[ASSERT] {n_fail} headline assertion(s) FAILED — "
              f"the manuscript contradicts the manifest.")
    elif n_warn:
        print(f"\n[ASSERT] checked assertions pass ({n_warn} warning(s) — "
              f"unverifiable, see above).")
    else:
        print("\n[ASSERT] all headline counts and magnitudes match the manifest.")

    # A headline contradiction is a real error: fail hard regardless of --strict.
    if n_fail:
        print(f"[EXIT 2] {n_fail} headline assertion failure(s).")
        return 2
    if args.strict and (n_unmatched or suspects):
        print(f"[STRICT] Exiting 1: {n_unmatched} unmatched number(s), "
              f"{len(suspects)} suspect backing(s).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
