"""Factor exposure of the Track A single-feature books, and their hedged P&L.

Track A features are tested against the FF5+UMD residual return, but the books
TA-FDR scores are dollar-neutral, not factor-neutral: a book that is short
high-volatility stocks is also short market beta. Its P&L then mixes the
residual effect the feature predicts with factor returns it does not. This
stage separates the two, so the worked example can say which one decides it.

For every Track A single-feature book (the 30 real books the TA-FDR power
stage builds with ``books.single_feature_book``):

  * full-sample FF5+UMD regression of the GROSS P&L (Newey-West errors), via
    ``factor_alpha.factor_regression``: market beta and alpha;
  * a factor-hedged NET book: on each day t the gross P&L minus beta' f_t, with
    beta estimated on the 252 trading days that end on t-1 (no look-ahead),
    minus the book's own trading cost. Hedging is assumed costless, which
    favours the hedged book.

Recorded (manifest, stage ``factor_hedge``):
  factor_hedge.track_a.example.*            the case-study feature
                                            (anatomy.track_a.example_feature)
  factor_hedge.track_a.max_hedged_net_sharpe, .max_hedged_feature
  factor_hedge.track_a.n_hedged_above_sr_star (SR* = 0.5), .n_features

Inputs:  data/processed/ta_fdr_power_books.parquet, FF5+UMD factor files
Output:  data/processed/factor_hedged_books.parquet

Run:
    python3 -u src/backtest/run_factor_hedged_books.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest.factor_alpha import (  # noqa: E402
    FACTOR_COLUMNS, factor_regression, load_ff6_daily)

BOOKS = ROOT / "data" / "processed" / "ta_fdr_power_books.parquet"
OUT = ROOT / "data" / "processed" / "factor_hedged_books.parquet"
TRACK = "track_a"
WINDOW = 252
ANN = 252
SR_STAR = 0.5


def trailing_hedged(gross: pd.Series, factors: pd.DataFrame, window: int = WINDOW) -> pd.Series:
    """Gross P&L minus beta' f_t, beta from OLS (with intercept) on t-window..t-1.

    The first ``window`` days have no estimate and are dropped.
    """
    joined = pd.concat([gross.rename("y"), factors[FACTOR_COLUMNS]], axis=1).dropna()
    y = joined["y"].to_numpy(float)
    X = joined[FACTOR_COLUMNS].to_numpy(float)
    out = np.full(len(y), np.nan)
    for t in range(window, len(y)):
        A = np.column_stack([np.ones(window), X[t - window:t]])
        beta = np.linalg.lstsq(A, y[t - window:t], rcond=None)[0][1:]
        out[t] = y[t] - X[t] @ beta
    return pd.Series(out, index=joined.index).dropna()


def sharpe(x: pd.Series) -> float:
    sd = float(x.std(ddof=1))
    return float(x.mean() / sd * np.sqrt(ANN)) if sd > 1e-15 else float("nan")


def feature_rows(books: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    feats = sorted({c.split("|")[1] for c in books.columns if c.startswith(f"{TRACK}|")})
    for feat in feats:
        gross = books[f"{TRACK}|{feat}|gross"]
        cost = books[f"{TRACK}|{feat}|cost"]
        reg = factor_regression(gross, factors)
        hedged_net = trailing_hedged(gross, factors) - cost
        hedged_net = hedged_net.dropna()
        net = (gross - cost).loc[hedged_net.index]
        rows.append({
            "feature": feat,
            "gross_bps_day": 1e4 * float(gross.mean()),
            "gross_mkt_beta": reg["betas"]["mkt_rf"]["beta"],
            "gross_alpha_bps_day": 1e4 * reg["alpha_daily"],
            "gross_alpha_t": reg["alpha_t"],
            "net_sharpe_same_days": sharpe(net),
            "hedged_net_sharpe": sharpe(hedged_net),
            "n_days_hedged": int(len(hedged_net)),
        })
    return pd.DataFrame(rows)


def main() -> int:
    if not BOOKS.exists():
        sys.exit(f"missing {BOOKS}; run src/backtest/run_ta_fdr_power.py first")
    books = pd.read_parquet(BOOKS)
    books.index = pd.to_datetime(books.index).normalize()
    factors = load_ff6_daily(start=str(books.index.min().date()),
                             end=str(books.index.max().date()))
    table = feature_rows(books, factors)
    table.to_parquet(OUT, index=False)
    print(table.sort_values("hedged_net_sharpe", ascending=False).to_string(index=False))

    ns = f"factor_hedge.{TRACK}"
    meta = {"hedge": f"trailing {WINDOW}-day FF5+UMD betas ending t-1, costless",
            "books": BOOKS.name}
    example = manifest.get(f"anatomy.{TRACK}.example_feature")
    if example is None:
        sys.exit("anatomy.track_a.example_feature is not in the manifest; "
                 "run src/fdr/record_feature_anatomy.py first")
    row = table.set_index("feature").loc[example]
    for key in ("gross_bps_day", "gross_mkt_beta", "gross_alpha_bps_day",
                "gross_alpha_t", "hedged_net_sharpe"):
        manifest.record(f"{ns}.example.{key}", float(row[key]), stage="factor_hedge",
                        track="A", meta={**meta, "feature": example})
    best = table.loc[table["hedged_net_sharpe"].idxmax()]
    manifest.record(f"{ns}.max_hedged_net_sharpe", float(best["hedged_net_sharpe"]),
                    stage="factor_hedge", track="A", meta=meta)
    manifest.record(f"{ns}.max_hedged_feature", str(best["feature"]),
                    stage="factor_hedge", track="A", meta=meta)
    manifest.record(f"{ns}.n_hedged_above_sr_star",
                    int((table["hedged_net_sharpe"] > SR_STAR).sum()),
                    stage="factor_hedge", track="A", meta={**meta, "sr_star": SR_STAR})
    manifest.record(f"{ns}.n_features", int(len(table)), stage="factor_hedge", track="A")
    print(f"\nexample {example}: hedged net SR {row['hedged_net_sharpe']:+.3f}; "
          f"best {best['feature']} {best['hedged_net_sharpe']:+.3f}")
    print(f"Saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
