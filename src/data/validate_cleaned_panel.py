"""Validate the cleaned price panel against an independently re-pulled source.

Why this exists
---------------
Section 4.4 of the manuscript claims the cleaned panel was checked against a
re-pulled, split- and dividend-adjusted series, and quotes per-name return
correlations, a count of confirmed >50% artefacts, and a count of unmatched
names. No script in the repository produced those figures. The claim was
therefore unverifiable from the artefacts we ship, which is the same defect the
rest of the pipeline was audited to remove: a number with no traceable source
is a number nobody can check, including us.

This regenerates the validation from scratch so the figures in the manuscript
are reproducible.

Method
------
For every ticker in the cleaned panel that yfinance still serves, pull the
auto-adjusted daily close over the in-sample window, align on common dates, and
compare daily returns against the cleaned series. Tickers yfinance no longer
serves are reported separately: they are delisted, and Screen 0's price floor
excludes them anyway.

The >50% single-day moves flagged by the sanitiser are cross-checked: a flagged
move is "confirmed as an artefact" when the adjusted source does not show a
comparable move on the same day, which is the signature of an unadjusted
corporate action in the raw feed.

Since the price audit of 2026-12-09 each ticker's history comes from one
source, yfinance or the 1-minute archive (column ``source`` of the panel), so
the figures are also reported per source. For a yfinance-sourced ticker the
check compares our split-adjusted, sanitised closes with yfinance's total-return
series: it tests the cleaning, and a low correlation marks a corporate action
the two adjust differently (a special dividend, a spin-off). For a 1-minute
ticker that yfinance still serves it is a cross-source comparison; the careful
version of that, on member-days only, is stage ``price_panel``.

Outputs
-------
    results/universe_v3/panel_validation.csv       per ticker
    results/universe_v3/panel_validation.json      headline figures
Manifest keys under ``validation.panel.*`` (all tickers) and
``validation.panel.<source>.*`` (source = yfinance or minute).

Run (network; ~10-20 min for the full panel):
    python3 -u src/data/validate_cleaned_panel.py
    python3 -u src/data/validate_cleaned_panel.py --limit 50   # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.manifest import record  # noqa: E402

OHLCV = ROOT / "data" / "processed" / "daily_ohlcv_v3.parquet"
MEMBERSHIP = ROOT / "datasets" / "sp500_daily_pit" / "membership_daily.parquet"
OUT_DIR = ROOT / "results" / "universe_v3"
OUT_CSV = OUT_DIR / "panel_validation.csv"
OUT_JSON = OUT_DIR / "panel_validation.json"

IS_START, IS_END = "2013-01-01", "2021-12-31"
SANITIZE_CAP = 0.50
BATCH = 40
SOURCE_GROUP = {"yfinance": "yfinance", "finnhub_1m_session": "minute"}
N_WORST = 2


def member_day_moves(panel: pd.DataFrame, membership: pd.DataFrame,
                     cap: float = SANITIZE_CAP) -> pd.DataFrame:
    """Daily moves beyond ``cap`` on index member-days, where Screen 0's clip can act.

    Returns are taken row to row within each ticker, as the feature pipeline
    takes them, so a symbol that changes hands after a gap shows its jump here.
    ``panel`` needs ticker, date, close, source; ``membership`` ticker, date.
    """
    p = panel.sort_values(["ticker", "date"]).copy()
    p["ret"] = p.groupby("ticker").close.pct_change()
    on = p.merge(membership[["ticker", "date"]].drop_duplicates(), on=["ticker", "date"])
    moves = on[on.ret.abs() > cap]
    return moves[["ticker", "date", "ret", "source"]].sort_values("date").reset_index(drop=True)


def summarise(df: pd.DataFrame, unmatched: list[str], source: dict[str, str]) -> dict:
    """Headline figures over all tickers and per source group.

    ``df`` has one row per validated ticker (ticker, return_correlation,
    n_flagged_gt50pct, n_confirmed_artefact); ``source`` maps every ticker
    tried to its source group.
    """
    def stats(d: pd.DataFrame, missing: list[str]) -> dict:
        c = d.return_correlation
        return {"n_tickers": int(len(d) + len(missing)), "n_validated": int(len(d)),
                "n_unmatched": int(len(missing)),
                "corr_median": float(c.median()) if len(c) else float("nan"),
                "corr_p05": float(c.quantile(0.05)) if len(c) else float("nan"),
                "n_flagged_total": int(d.n_flagged_gt50pct.sum()),
                "n_confirmed_artefact": int(d.n_confirmed_artefact.sum())}

    c = df.return_correlation
    out = {**stats(df, unmatched),
           "corr_min": float(c.min()), "corr_max": float(c.max()),
           "corr_p95": float(c.quantile(0.95)),
           "unmatched_tickers": sorted(unmatched), "by_source": {}}
    groups = df.ticker.map(source)
    for group in sorted(set(source.values())):
        d = df[groups == group]
        out["by_source"][group] = stats(d, [t for t in unmatched if source.get(t) == group])
        if group == "yfinance":
            worst = d.nsmallest(N_WORST, "return_correlation")
            out["by_source"][group]["worst"] = [
                {"ticker": r.ticker, "corr": float(r.return_correlation),
                 **({"date": r.max_diff_date, "ours_pct": 100 * r.max_diff_ours,
                     "theirs_pct": 100 * r.max_diff_theirs}
                    if hasattr(r, "max_diff_date") else {})}
                for r in worst.itertuples()]
    return out


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="validate only the first N tickers")
    args = ap.parse_args()

    import yfinance as yf

    panel = pd.read_parquet(OHLCV, columns=["ticker", "date", "close", "source"])
    panel = panel[(panel.date >= IS_START) & (panel.date <= IS_END)]
    # one source per ticker (rebuild_price_panel.sh guarantees it)
    source = {t: SOURCE_GROUP.get(s, s)
              for t, s in panel.groupby("ticker").source.agg(lambda s: s.mode().iloc[0]).items()}
    wide = panel.pivot(index="date", columns="ticker", values="close").sort_index()
    tickers = sorted(wide.columns)
    if args.limit:
        tickers = tickers[: args.limit]
    log(f"panel: {len(wide):,} dates x {len(tickers)} tickers over {IS_START}..{IS_END}")

    ours = wide[tickers].pct_change()

    rows, unmatched = [], []
    t0 = time.time()
    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i : i + BATCH]
        try:
            px = yf.download(chunk, start=IS_START, end=IS_END, progress=False,
                             auto_adjust=True, threads=True)["Close"]
        except Exception as exc:                      # network or symbol errors
            log(f"  [warn] batch {i//BATCH}: {exc}")
            unmatched.extend(chunk)
            continue
        if isinstance(px, pd.Series):
            px = px.to_frame(chunk[0])
        theirs = px.pct_change()
        for t in chunk:
            if t not in theirs.columns or theirs[t].notna().sum() < 100:
                unmatched.append(t)
                continue
            a, b = ours[t].align(theirs[t], join="inner")
            both = pd.concat([a, b], axis=1).dropna()
            if len(both) < 100:
                unmatched.append(t)
                continue
            corr = float(both.iloc[:, 0].corr(both.iloc[:, 1]))
            flagged = both[both.iloc[:, 0].abs() > SANITIZE_CAP]
            confirmed = int((flagged.iloc[:, 1].abs() < SANITIZE_CAP / 2).sum()) if len(flagged) else 0
            # the day the two disagree most, which names the corporate action
            day = (both.iloc[:, 0] - both.iloc[:, 1]).abs().idxmax()
            rows.append({"ticker": t, "n_overlap": len(both), "return_correlation": corr,
                         "n_flagged_gt50pct": len(flagged), "n_confirmed_artefact": confirmed,
                         "max_diff_date": str(pd.Timestamp(day).date()),
                         "max_diff_ours": float(both.iloc[:, 0][day]),
                         "max_diff_theirs": float(both.iloc[:, 1][day])})
        log(f"  {min(i+BATCH, len(tickers)):>4}/{len(tickers)} tickers  "
            f"({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows).sort_values("return_correlation")
    df["source"] = df.ticker.map(source)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    summary = {**summarise(df, unmatched, {t: source[t] for t in tickers}),
               "window": f"{IS_START}..{IS_END}"}
    moves = member_day_moves(panel.assign(source=panel.ticker.map(source)),
                             pd.read_parquet(MEMBERSHIP, columns=["ticker", "date"]))
    summary["member_day_moves"] = {
        "n": int(len(moves)),
        "by_source": {g: int((moves.source == g).sum()) for g in sorted(set(source.values()))},
        "moves": [{"ticker": r.ticker, "date": str(r.date.date()), "ret": float(r.ret),
                   "source": r.source} for r in moves.itertuples()],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    for k in ("n_tickers", "n_validated", "n_unmatched", "corr_p05", "corr_p95", "corr_median",
              "n_flagged_total", "n_confirmed_artefact"):
        record(f"validation.panel.{k}", summary[k], stage="validation")
    record("validation.panel.member_day_moves_gt50pct", summary["member_day_moves"]["n"],
           stage="validation")
    for group, n in summary["member_day_moves"]["by_source"].items():
        record(f"validation.panel.{group}.member_day_moves_gt50pct", n, stage="validation")
    for group, stats in summary["by_source"].items():
        for k, v in stats.items():
            if k == "worst":
                for i, w in enumerate(v, start=1):
                    for field, value in w.items():
                        record(f"validation.panel.{group}.worst_{i}_{field}", value,
                               stage="validation")
            elif not (isinstance(v, float) and np.isnan(v)):
                record(f"validation.panel.{group}.{k}", v, stage="validation")

    log("\n=== panel validation ===")
    log(f"  validated {summary['n_validated']} tickers, {summary['n_unmatched']} unmatched")
    log(f"  return correlation: median {summary['corr_median']:.3f}, "
        f"5th-95th {summary['corr_p05']:.2f}-{summary['corr_p95']:.2f}, "
        f"min {summary['corr_min']:.2f}")
    log(f"  flagged >50% moves: {summary['n_flagged_total']}, "
        f"confirmed as artefacts: {summary['n_confirmed_artefact']}")
    log(f"  member-day moves beyond {SANITIZE_CAP:.0%}: {summary['member_day_moves']['n']} "
        f"{summary['member_day_moves']['by_source']}")
    log(f"\nSaved -> {OUT_CSV}\nSaved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
