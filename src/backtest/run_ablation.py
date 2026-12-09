"""Component ablation of the deployed composite: FDR selection x SHAP weighting.

Four Track A books, each built exactly as the deployed composite is
(``books.composite_book``: cross-sectionally standardised features, Screen 0,
water-fill cap, base costs, weekly rebalancing), differing only in the two
signal-construction choices CAVAL makes:

    baseline   : BH-selected features, signed SHAP weights   (the deployed book)
    bh_equal   : BH-selected features, signed equal weights
    all_shap   : all 30 features,      signed SHAP weights
    all_equal  : all 30 features,      signed equal weights

Every weighting carries the sign of the feature's in-sample mean IC
(``run_pbo_selection_path.signal_weights``), so the variants differ in which
features enter and how much each counts, never in direction. Selection and
weights are frozen from the 2013-2021 analysis, and each book is scored in sample
and on the exploratory 2022-2024 window. The baseline must reproduce the deployed
figure of each window (manifest) or the run fails.

An earlier version ablated Track B on raw (unstandardised) features in the
exploratory window only, while the paper's ablation discusses the deployed
Track A book.

Output:
    data/processed/ablation_oos.parquet
    data/processed/is_pnl_track_a.parquet   daily P&L of the deployed in-sample
                                            book (the baseline row), for Fig. 1
    manifest: ablation.track_a.<variant>.<window>.{gross_sr, net_sr, cost_drag_bps,
                                                  n_features}
              for window in {is, expl}

Run:
    python3 -u src/backtest/run_ablation.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest import books  # noqa: E402
from src.backtest.portfolio import PortfolioSimulator  # noqa: E402
from src.backtest.run_holdout import build_returns_vol_adv_holdout  # noqa: E402
from src.backtest.run_oos_attribution import book_metrics  # noqa: E402
from src.fdr import run_pbo_selection_path as sp  # noqa: E402

TRACK = "track_a"
REBAL_FREQ = 5
OUT = ROOT / "data" / "processed" / "ablation_oos.parquet"
IS_PNL = ROOT / "data" / "processed" / "is_pnl_track_a.parquet"
TOLERANCE = 5e-3

# (key, label, selection rule, weighting)
VARIANTS = (
    ("baseline", "Baseline (BH + SHAP)", "bh", "shap"),
    ("bh_equal", "BH + equal weights", "bh", "equal"),
    ("all_shap", "All features + SHAP", "all", "shap"),
    ("all_equal", "All features + equal weights", "all", "equal"),
)

# (key, start, end, manifest key of the deployed book's net Sharpe ratio)
WINDOWS = (
    ("is", sp.IS_START, sp.IS_END, "backtest.track_a.is_net_sharpe_weekly"),
    ("expl", "2022-01-01", "2024-12-31", "window.exploratory_2022_2024.track_a.net_sharpe"),
)


def log(msg: str) -> None:
    print(msg, flush=True)


def window_panel(ohlcv: pd.DataFrame, tickers: list[str], window: str, start: str, end: str):
    """The market panel each window's deployed book is scored on.

    In sample this is the panel of the in-sample stages (returns clipped at
    +/-50%); out of sample it is run_holdout's, so the baseline reproduces the
    window evaluation.
    """
    if window == "is":
        return books.load_market_panel(ohlcv, tickers, start, end)
    returns, vol, adv, _ = build_returns_vol_adv_holdout(ohlcv, tickers, start, end)
    return returns, vol, adv


def check_reproduces(window: str, net_sr: float, deployed) -> None:
    """Fail when the baseline book does not reproduce the deployed figure."""
    if deployed is None:
        raise RuntimeError(f"{window}: deployed net Sharpe ratio missing from the manifest")
    if abs(net_sr - float(deployed)) > TOLERANCE:
        raise RuntimeError(f"{window}: baseline net SR {net_sr:+.4f} does not reproduce the "
                           f"deployed figure {float(deployed):+.4f}")


def main() -> int:
    t0 = time.time()
    log(f"=== Component ablation: {TRACK} ===")
    feat_df = pd.read_parquet(sp.FEAT_PATH)
    fdr = pd.read_parquet(sp.FDR_PATH)
    shap_df = pd.read_parquet(sp.SHAP_PATH)
    ohlcv = pd.read_parquet(sp.OHLCV_PATH)
    track_fdr = fdr.loc[fdr["track"] == TRACK].reset_index(drop=True)
    shap_summary = (shap_df.loc[shap_df["track"] == TRACK]
                    .groupby("feature")["mean_abs_shap"].mean())
    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    base = sp.COST_SETTINGS[0]
    sim = PortfolioSimulator(config_path=str(sp.CFG_PATH), spread_bps=base["spread_bps"],
                             impact_coeff=base["impact_coeff"])

    rows = []
    for window, start, end, deployed_key in WINDOWS:
        panel = window_panel(ohlcv, tickers, window, start, end)
        for key, label, rule, weighting in VARIANTS:
            feats = sp.selected_features(rule, track_fdr)
            weights = sp.signal_weights(feats, weighting, track_fdr, shap_summary)
            pnl = books.composite_book(feat_df, weights, panel, sim,
                                       rebal_freq=REBAL_FREQ, start=start, end=end)
            m = book_metrics(pnl)
            if key == "baseline":
                check_reproduces(window, m["net_sr"], manifest.get(deployed_key))
                if window == "is":
                    pnl.to_parquet(IS_PNL)   # the deployed in-sample book (Fig. 1)
            rows.append({"track": TRACK, "window": window, "variant": key, "label": label,
                         "n_features": len(feats), **m})
            log(f"  {window:4s} {label:<30s} ({len(feats):2d}): gross {m['gross_sr']:+.3f}  "
                f"net {m['net_sr']:+.3f}  drag {m['cost_drag_bps']:.0f} bps")

    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)
    for r in out.itertuples():
        ns = f"ablation.{TRACK}.{r.variant}.{r.window}"
        meta = {"rebal": REBAL_FREQ, "weights_frozen_from": f"{sp.IS_START}..{sp.IS_END}"}
        manifest.record(f"{ns}.gross_sr", float(r.gross_sr), stage="ablation", track="A", meta=meta)
        manifest.record(f"{ns}.net_sr", float(r.net_sr), stage="ablation", track="A", meta=meta)
        manifest.record(f"{ns}.cost_drag_bps", float(r.cost_drag_bps), stage="ablation",
                        track="A", meta=meta)
        manifest.record(f"{ns}.n_features", int(r.n_features), stage="ablation", track="A",
                        meta=meta)
    log(f"Saved -> {OUT} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
