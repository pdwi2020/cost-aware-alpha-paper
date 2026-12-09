"""Feature-group attribution of the deployed composite: standalone and leave-one-out.

Decomposes the Track A in-sample book (Section "Attribution of Track A IS
Performance" and Supplementary Section S6) by the economic theme of its
BH-selected features. Every book is built exactly as the deployed composite is,
through ``books.composite_book`` (cross-sectionally standardised features,
Screen 0, water-fill cap, base costs, weekly rebalancing), with the signed SHAP
weights of ``run_pbo_selection_path.signal_weights`` renormalised over the
features the book holds. The full book therefore reproduces the deployed
in-sample net Sharpe ratio, which the run checks against the manifest.

An earlier version summed the raw (unstandardised) features, the v3 composite,
so its numbers described a book the paper no longer deploys.

Feature groups (matched against the BH-selected set at run time):
  Momentum / return   : mom_12_1, ret_1d, ret_5d, ret_21d, ret_63d, ret_252d
  Sector-crowding     : corr_SPY, corr_QQQ and the eleven sector-ETF correlations
  Liquidity / vol     : amihud, roll_spread, vol_21d, sharpe_21d, vol_sig_ratio,
                        vol_clock, vwap_dev, overnight_gap
  Macro-interaction   : beta_x_vix, beta_x_term_spread, credit_beta_x_credit

Two modes:
  standalone : a book holding only the group's features. Standalone books do not
               add up to the full book (position sizing is non-linear).
  LOGO       : the full book without the group; the group's contribution is
               SR(full) - SR(full without the group).

Output:
    data/processed/oos_attribution.parquet
    manifest: attribution.track_a.full_net_sr and, per group,
              attribution.track_a.<group>.{n_features, standalone_net_sr,
              standalone_gross_sr, standalone_cost_drag_bps, logo_contribution}

Run:
    python3 -u src/backtest/run_oos_attribution.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest import books  # noqa: E402
from src.backtest.portfolio import PortfolioSimulator  # noqa: E402
from src.fdr import run_pbo_selection_path as sp  # noqa: E402

TRACK = "track_a"
START, END = sp.IS_START, sp.IS_END
REBAL_FREQ = 5
ANN = 252.0
OUT = ROOT / "data" / "processed" / "oos_attribution.parquet"

# (manifest key, label in the tables, candidate features)
GROUPS = (
    ("momentum", "Momentum / return",
     ("mom_12_1", "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_252d")),
    ("sector", "Sector-crowding",
     ("corr_SPY", "corr_QQQ", "corr_XLK", "corr_XLE", "corr_XLF", "corr_XLY",
      "corr_XLP", "corr_XLI", "corr_XLB", "corr_XLU", "corr_XLV", "corr_XLC",
      "corr_XLRE")),
    ("liq_vol", "Liquidity / volatility",
     ("amihud", "roll_spread", "vol_21d", "sharpe_21d", "vol_sig_ratio",
      "vol_clock", "vwap_dev", "overnight_gap")),
    ("macro", "Macro-interaction",
     ("beta_x_vix", "beta_x_term_spread", "credit_beta_x_credit")),
)


def log(msg: str) -> None:
    print(msg, flush=True)


def group_members(selected: list[str]) -> dict[str, list[str]]:
    """Selected features in each group, in selection order; empty groups dropped.

    Every selected feature must belong to exactly one group, so the groups
    partition the book and the leave-one-out books are well defined.
    """
    members = {key: [f for f in selected if f in cands] for key, _, cands in GROUPS}
    placed = [f for fs in members.values() for f in fs]
    missing = sorted(set(selected) - set(placed))
    if missing:
        raise ValueError(f"selected features in no group: {missing}")
    if len(placed) != len(set(placed)):
        raise ValueError("a feature belongs to two groups")
    return {k: v for k, v in members.items() if v}


def book_metrics(pnl: pd.DataFrame) -> dict[str, float]:
    """Annualised gross and net Sharpe ratios and cost drag of one book."""
    def sr(x: pd.Series) -> float:
        sd = float(x.std(ddof=1))
        return float(x.mean() / sd * np.sqrt(ANN)) if sd > 1e-15 else float("nan")

    cost = pnl["gross_pnl"] - pnl["net_pnl"]
    return {"gross_sr": sr(pnl["gross_pnl"]), "net_sr": sr(pnl["net_pnl"]),
            "cost_drag_bps": float(cost.mean() * ANN * 1e4)}


def main() -> int:
    t0 = time.time()
    log(f"=== Feature-group attribution: {TRACK}, {START} to {END} ===")
    feat_df = pd.read_parquet(sp.FEAT_PATH)
    fdr = pd.read_parquet(sp.FDR_PATH)
    shap_df = pd.read_parquet(sp.SHAP_PATH)
    track_fdr = fdr.loc[fdr["track"] == TRACK].reset_index(drop=True)
    shap_summary = (shap_df.loc[shap_df["track"] == TRACK]
                    .groupby("feature")["mean_abs_shap"].mean())
    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    panel = books.load_market_panel(pd.read_parquet(sp.OHLCV_PATH), tickers, START, END)
    base = sp.COST_SETTINGS[0]
    sim = PortfolioSimulator(config_path=str(sp.CFG_PATH), spread_bps=base["spread_bps"],
                             impact_coeff=base["impact_coeff"])

    selected = sp.selected_features("bh", track_fdr)
    groups = group_members(selected)
    log(f"BH-selected: {selected}")

    def run(feats: list[str]) -> dict[str, float]:
        weights = sp.signal_weights(feats, "shap", track_fdr, shap_summary)
        pnl = books.composite_book(feat_df, weights, panel, sim,
                                   rebal_freq=REBAL_FREQ, start=START, end=END)
        return book_metrics(pnl)

    full = run(selected)
    log(f"full book: net SR {full['net_sr']:+.3f} (gross {full['gross_sr']:+.3f})")
    deployed = manifest.get("backtest.track_a.is_net_sharpe_weekly")
    if deployed is not None and abs(full["net_sr"] - float(deployed)) > 5e-3:
        raise RuntimeError(f"full book net SR {full['net_sr']:+.4f} does not reproduce the "
                           f"deployed in-sample figure {float(deployed):+.4f}")

    labels = {key: label for key, label, _ in GROUPS}
    rows = [{"group": "full", "label": "Full book (BH-selected)", "mode": "full",
             "n_features": len(selected), **full, "logo_contribution": np.nan}]
    for key, feats in groups.items():
        alone = run(feats)
        rest = [f for f in selected if f not in feats]
        without = run(rest) if rest else None
        contribution = full["net_sr"] - without["net_sr"] if without else full["net_sr"]
        rows.append({"group": key, "label": labels[key], "mode": "standalone",
                     "n_features": len(feats), **alone,
                     "logo_contribution": contribution})
        log(f"{labels[key]:<24} ({len(feats)}): standalone net {alone['net_sr']:+.3f}, "
            f"leave-one-out contribution {contribution:+.3f}")

    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)

    ns = f"attribution.{TRACK}"
    meta = {"window": f"{START}..{END}", "rebal": REBAL_FREQ, "weights": "signed SHAP"}
    manifest.record(f"{ns}.full_net_sr", full["net_sr"], stage="attribution",
                       track="A", meta=meta)
    for r in out[out["mode"] == "standalone"].itertuples():
        manifest.record(f"{ns}.{r.group}.n_features", int(r.n_features),
                           stage="attribution", track="A", meta=meta)
        manifest.record(f"{ns}.{r.group}.standalone_net_sr", float(r.net_sr),
                           stage="attribution", track="A", meta=meta)
        manifest.record(f"{ns}.{r.group}.standalone_gross_sr", float(r.gross_sr),
                           stage="attribution", track="A", meta=meta)
        manifest.record(f"{ns}.{r.group}.standalone_cost_drag_bps", float(r.cost_drag_bps),
                           stage="attribution", track="A", meta=meta)
        manifest.record(f"{ns}.{r.group}.logo_contribution", float(r.logo_contribution),
                           stage="attribution", track="A", meta=meta)
    log(f"Saved -> {OUT} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
