#!/usr/bin/env python3
"""
tools/regenerate_numbers.py — Emit LaTeX macros from the results manifest.

Every number in the manuscript should come from here, because the alternative
is what the Array submission did: numbers typed by hand, which drifted apart
from the tables (a momentum Sharpe labelled as the wrong window, an in-sample
row still carrying superseded cost and turnover figures).

    \\input{generated_numbers}
    ... the in-sample net Sharpe is \\SynthesisTrackAIsNetSharpeWeekly.

What changed in v3
------------------
1. **Scalars only.** The old version ran ``str()`` over whatever it found, so a
   manifest entry holding a dict produced a macro containing a printed Python
   dict. Structured entries are now skipped and listed in the header, so they
   are visible rather than silently mangled.
2. **Formatting by quantity.** Sharpe ratios carry an explicit sign and three
   decimals, p-values collapse to ``< 0.001`` when tiny, percentages get two
   decimals, counts get thousands separators.
3. **Collisions are not silently resolved.** Two manifest keys that sanitise to
   the same macro name previously let "the last key win". Each now gets a
   distinct suffixed macro, and ``--strict`` exits non-zero.

Usage:
    python3 tools/regenerate_numbers.py
    python3 tools/regenerate_numbers.py --strict
    python3 tools/regenerate_numbers.py --manifest path/to/manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "results" / "manifest" / "manifest.json"
DEFAULT_OUT = ROOT / "paper" / "generated_numbers.tex"

DEFAULT_PRECISION = 4
SUFFIXES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

LATEX_ESCAPES = [
    ("\\", r"\textbackslash{}"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("&", r"\&"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
]


def sanitise_key(key: str) -> str:
    """Convert a dot-namespaced manifest key to a valid LaTeX macro name.

    A LaTeX control sequence may not contain digits, so digits are spelled out
    rather than deleted. Deleting them collapsed every ARV threshold onto one
    name (``arv_0p15``, ``arv_0p3``, ``arv_0p5`` and ``arv_0p75`` all became
    ``SensitivityTrackAArvp``) and likewise every capacity tier, so the macro
    for "ARV at the economic threshold" silently resolved to ARV at 0.15.

    ``capitalize()`` lowercases the rest of each part, so an inner capital does
    not survive; that quirk is kept because it is harmless once digits are.

        "oos.trackB.net_sharpe"      -> "OosTrackbNetSharpe"  (lowercase b)
        "fdr.track_a.n_selected"     -> "FdrTrackANSelected"
        "sensitivity.track_a.arv_0p5"-> "SensitivityTrackAArvZeropFive"
    """
    digit_words = {
        "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
        "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
    }
    parts = re.split(r"[._\-]+", key)
    camel = "".join(p.capitalize() for p in parts if p)
    camel = "".join(digit_words.get(ch, ch) for ch in camel)
    camel = re.sub(r"[^A-Za-z]", "", camel)
    return camel if camel else "UnknownKey"


def _is_scalar(value) -> bool:
    return isinstance(value, (bool, int, float, str))


# Last key segment of a quantity that is a count: n_days, nw_maxlags, family_size, ...
COUNT_KEY = re.compile(r"^(n|num)_|(^|_)(n|maxlags|lags|count|days|tickers|cells|splits|"
                       r"trials|folds|size|configs|features|names)$")


def format_value(value, key: str = "") -> str:
    """Format one scalar for LaTeX, choosing precision from what it measures."""
    k = key.lower()

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, int):
        return f"{value:,}" if abs(value) >= 10_000 else str(value)

    if isinstance(value, float):
        if math.isnan(value):
            return r"\textit{n/a}"
        if math.isinf(value):
            return r"$\infty$" if value > 0 else r"$-\infty$"

        # Counts stored as floats (parquet columns, JSON round trips): print
        # them as integers, not "167.0000" or "+4.000".
        if value.is_integer() and COUNT_KEY.search(k.rsplit(".", 1)[-1]):
            return format_value(int(value), key)

        # p-values: readers care about the threshold, not the digits.
        if re.search(r"(^|[._])p(value|_val)?($|[._])|pval|_p$", k):
            if 0 <= value < 0.001:
                return "< 0.001"
            return f"{value:.3f}"

        # A minimum detectable Sharpe is a magnitude, so it carries no sign.
        if "min_detectable" in k:
            return f"{value:.2f}"

        # Days needed for a power target are a count; years of them, one decimal.
        last = k.rsplit(".", 1)[-1]
        if "days_required" in k or "required_days" in k:
            return format_value(int(round(value)), key)
        if "years" in k:
            return f"{value:.1f}"

        # DSR and PBO are probabilities, not Sharpe ratios ("dsr" contains "sr").
        # ARV is a share of the cost grid; the prose prints it as a percentage.
        if last.startswith("arv_"):
            return f"{100 * value:.0f}"
        # Other shares (turnover split): whole percentages as well.
        if last.endswith("_frac"):
            return f"{100 * value:.0f}"
        # Brier skill score: a signed skill, three decimals (+0.010).
        if last.startswith("bss_"):
            return f"{value:+.3f}"
        # Brier score and calibration error: four decimals (0.2474, 0.0024).
        if last.startswith(("brier_", "ece_")):
            return f"{value:.4f}"
        # Price-panel provenance: shares and coverage in percent (12.1%, 91.3%),
        # the identity-mismatch share to two decimals (0.81%), correlations to
        # three (0.999).
        if k.startswith("data.") and last == "identity_member_days_pct":
            return f"{value:.2f}"
        if k.startswith("data.") and last.endswith("_pct"):
            return f"{value:.1f}"
        if k.startswith("data.") and "corr" in last:
            return f"{value:.3f}"
        # Panel validation against Yahoo: the median to four decimals (0.9995),
        # quantiles to three (0.995), single exceptions to two (KDP 0.49).
        if k.startswith("validation.panel.") and "corr" in last:
            if "worst" in last or ".minute." in k:
                return f"{value:.2f}"
            return f"{value:.4f}" if last == "corr_median" else f"{value:.3f}"
        if k.startswith("validation.panel.") and last.endswith("_pct"):
            return f"{value:+.0f}"
        # Annual-snapshot agreement with the daily membership (0.59).
        if k.startswith("data.") and last.startswith("jaccard"):
            return f"{value:.2f}"
        # Conformal coverage in percent, as the text prints it (88.4%).
        if k.startswith(("aci.", "calibration.conformal.")) and last.endswith("_pct"):
            return f"{value:.1f}"
        # Mean absolute coverage error, percentage points (3.01).
        if last.endswith("_mad_pp"):
            return f"{value:.2f}"
        # Conformal quantiles (0.049) and their calm/stressed ratio (0.70).
        if last.startswith("q_hat_"):
            return f"{value:.3f}"
        if last == "q_calm_over_stressed":
            return f"{value:.2f}"
        # Conformal gate: share of days de-risked in percent, Calmar ratio,
        # and the fixed stressed-regime leverage multiplier.
        if last == "frac_days_derisked":
            return f"{100 * value:.1f}"
        if last == "calmar":
            return f"{value:.3f}"
        if last.startswith("m_stressed"):
            return f"{value:.2f}"
        # Turnover multiples under a turnover namespace (24.0x a year).
        if ".turnover." in k and last.endswith("_annual"):
            return f"{value:.1f}"
        if last in ("dsr", "deployed_dsr", "pbo"):
            return "< 0.001" if 0 <= value < 0.001 else f"{value:.3f}"

        # A standard error is a magnitude, so it carries no sign.
        if last.startswith("se_"):
            return f"{value:.3f}"

        # t-statistics of the worked example (-6.40), Kendall's tau between
        # strategy rankings (0.571) and detection power (0.132).
        if last in ("naive_t", "hac_t", "boot_implied_t"):
            return f"{value:+.2f}"
        if last == "kendall_tau_mean":
            return f"{value:.3f}"
        if last.startswith("power_"):
            return f"{value:.3f}"

        # A leave-one-group-out contribution is a difference of Sharpe ratios.
        if last == "logo_contribution":
            return f"{value:+.3f}"
        # Sharpe ratios and returns: sign matters, three decimals is plenty.
        if any(t in last for t in ("sharpe", "_sr", "sr_", "alpha", "ic_bar", "slope")):
            return f"{value:+.3f}"

        # Impact coefficients as written in the grid (0.05, 0.142, 1.00).
        if last == "eta" or last.startswith("eta_"):
            s = f"{value:.3f}".rstrip("0")
            return s if len(s.split(".")[1]) >= 2 else f"{value:.2f}"

        # Estimated half-spread quantiles: one decimal at every magnitude.
        if k.startswith("costs.spread."):
            return f"{value:.1f}"

        # Costs in basis points: whole bps once they are large, else two decimals.
        # (The baseline battery names its drag "cost_drag", in bps a year.)
        if "bps" in last or last == "cost_drag":
            return f"{value:.0f}" if abs(value) >= 10 else f"{value:.2f}"

        # Turnover multiples (52.7x a year).
        if "turnover" in last:
            return f"{value:.1f}"

        # Percentages and coverage.
        if any(t in k for t in ("pct", "percent", "coverage", "rate")):
            return f"{value:.2f}"

        if abs(value) < 1e6 and (value == 0 or abs(value) >= 1e-4):
            return f"{value:.{DEFAULT_PRECISION}f}"
        return f"{value:.{DEFAULT_PRECISION}e}"

    s = str(value)
    # Classification labels are read as words in prose ("practically null").
    if k.endswith("classification"):
        s = s.replace("_", " ")
    for char, replacement in LATEX_ESCAPES:
        s = s.replace(char, replacement)
    # Feature names are set in typewriter type everywhere in the manuscript.
    # (Only scalars reach this point, so a string under a *_feature key is a name.)
    if k.rsplit(".", 1)[-1].endswith("_feature"):
        s = rf"\texttt{{{s}}}"
    return s


# Macros that render a mean and its dispersion as one "a \pm b" cell. The
# per-key macros above cannot do this, and the alternative was a hand-typed
# table cell, which is how the MLP row came to hold a pre-v3 value while the
# rest of its table had moved on.
PAIRED_MACROS = {
    "MLPicA": ("models.track_a.mlp_ic_mean", "models.track_a.mlp_ic_std"),
    "MLPicB": ("models.track_b.mlp_ic_mean", "models.track_b.mlp_ic_std"),
}


def _paired_macros(manifest: dict, emitted: dict[str, str]) -> list[str]:
    """Emit "$mean \\pm std$" macros, or a macro that fails the LaTeX build.

    A missing input must not silently render an empty cell: an undefined
    control sequence stops the build, which is the behaviour we want when the
    stage that produces the number has not been run.
    """
    lines: list[str] = []
    for macro, (mean_key, std_key) in sorted(PAIRED_MACROS.items()):
        mean = manifest.get(mean_key, {})
        std = manifest.get(std_key, {})
        mean_v = mean.get("value") if isinstance(mean, dict) else mean
        std_v = std.get("value") if isinstance(std, dict) else std
        lines.append("")
        if mean_v is None or std_v is None:
            missing = mean_key if mean_v is None else std_key
            lines.append(f"% {macro}: NOT EMITTED — {missing} absent from the manifest.")
            lines.append(f"% Run the stage that writes it; \\{macro} stays undefined so the build fails.")
            continue
        rendered = f"${float(mean_v):.3f} \\pm {abs(float(std_v)):.3f}$"
        lines.append(f"% {macro}: {mean_key} +/- {std_key}")
        lines.append(f"\\providecommand{{\\{macro}}}{{{rendered}}}")
        lines.append(f"\\renewcommand{{\\{macro}}}{{{rendered}}}")
        emitted[macro] = f"{mean_key} +/- {std_key}"
    return lines


def build_lines(manifest: dict, manifest_path: Path) -> tuple[list[str], dict]:
    """Return the .tex lines plus a report of what was emitted and skipped."""
    emitted: dict[str, str] = {}
    skipped_structured: list[str] = []
    skipped_null: list[str] = []
    collisions: dict[str, list[str]] = {}
    body: list[str] = []

    for key in sorted(manifest.keys()):
        entry = manifest[key]
        value = entry.get("value") if isinstance(entry, dict) else entry

        if value is None:
            skipped_null.append(key)
            continue
        if not _is_scalar(value):
            skipped_structured.append(key)
            continue

        macro = sanitise_key(key)
        collisions.setdefault(macro, []).append(key)
        if len(collisions[macro]) > 1:
            # Distinct name rather than silent overwrite.
            macro = f"{macro}{SUFFIXES[min(len(collisions[macro]) - 1, len(SUFFIXES) - 1)]}"

        meta_bits = [f"key={key}"]
        if isinstance(entry, dict):
            if entry.get("stage"):
                meta_bits.append(f"stage={entry['stage']}")
            if entry.get("track"):
                meta_bits.append(f"track={entry['track']}")
            if entry.get("universe"):
                meta_bits.append(f"universe={entry['universe']}")
            if entry.get("spec_hash"):
                meta_bits.append(f"spec={str(entry['spec_hash'])[:8]}")

        rendered = format_value(value, key)
        body.append("")
        body.append(f"% {' | '.join(meta_bits)}")
        body.append(f"\\providecommand{{\\{macro}}}{{{rendered}}}")
        body.append(f"\\renewcommand{{\\{macro}}}{{{rendered}}}")
        emitted[macro] = key

    body.extend(_paired_macros(manifest, emitted))

    spec_hashes = {
        str(e.get("spec_hash"))[:8]
        for e in manifest.values()
        if isinstance(e, dict) and e.get("spec_hash")
    }

        # A repo-relative source path, so the shipped file names no local directory.
    resolved = manifest_path.resolve()
    source = resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved.name

    header = [
        "% generated_numbers.tex — AUTO-GENERATED by tools/regenerate_numbers.py",
        f"% Source: {source}",
        f"% Generated: {datetime.now(timezone.utc).isoformat()}",
        f"% Spec hash(es): {', '.join(sorted(spec_hashes)) or 'none recorded'}",
        "% DO NOT EDIT BY HAND — re-run tools/regenerate_numbers.py",
        "%",
        r"% Usage:  \input{generated_numbers}  then  \SynthesisTrackAIsNetSharpeWeekly",
        "%",
        f"% Emitted {len(emitted)} macro(s).",
    ]
    if skipped_structured:
        header.append(
            f"% Skipped {len(skipped_structured)} structured entry/entries "
            "(dict or list values cannot be a macro):"
        )
        header.extend(f"%   - {k}" for k in skipped_structured)
    if skipped_null:
        header.append(f"% Skipped {len(skipped_null)} null-valued entry/entries.")

    report = {
        "n_emitted": len(emitted),
        "skipped_structured": skipped_structured,
        "skipped_null": skipped_null,
        "collisions": {m: ks for m, ks in collisions.items() if len(ks) > 1},
    }
    return header + body + ["", "% end of generated_numbers.tex"], report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate paper/generated_numbers.tex from the manifest."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--strict", action="store_true",
                        help="Exit non-zero on macro-name collisions or an empty manifest.")
    args = parser.parse_args(argv)

    if not args.manifest.exists():
        print(f"[WARN] Manifest not found: {args.manifest}", file=sys.stderr)
        manifest: dict = {}
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    lines, report = build_lines(manifest, args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[OK] Wrote {report['n_emitted']} macro(s) to {args.out}")
    if report["skipped_structured"]:
        print(f"[INFO] Skipped {len(report['skipped_structured'])} structured entries "
              "(listed in the file header).")
    if report["skipped_null"]:
        print(f"[INFO] Skipped {len(report['skipped_null'])} null-valued entries.")
    if report["collisions"]:
        print("[WARN] Macro-name collisions (each key got a suffixed macro):")
        for macro, keys in report["collisions"].items():
            print(f"  \\{macro} <- {keys}")

    if args.strict:
        if report["collisions"]:
            print("[FAIL] --strict: collisions present.", file=sys.stderr)
            return 2
        if report["n_emitted"] == 0:
            print("[FAIL] --strict: no macros emitted.", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
