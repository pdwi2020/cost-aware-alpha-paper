"""IS net Sharpe of the deployed recipe re-run on the intercept-free target (R1-7b).

Deployed recipe: BH-selected features, weights = sign(IC_bar) x mean|SHAP|,
weekly rebalance, base costs (3 bps half-spread, eta = 0.10), Screen 0, IS
2013-2021. Here the BH set and the signs come from ``fdr_no_intercept.parquet``
and the SHAP weights from ``shap_summary_no_intercept.parquet`` (both produced on
``target_track_a_no_intercept``); everything else is the deployed code path.

Run (after run_fdr_no_intercept.py and shap_analysis.py --no-intercept-target):
    python3 -u src/fdr/run_no_intercept_book.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest
from src.backtest import books
from src.backtest.portfolio import PortfolioSimulator
from src.fdr import run_pbo_selection_path as sp
from src.fdr.dsr import deflated_sharpe

PROC = ROOT / "data" / "processed"
NS = "fdr_no_intercept.track_a"


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> dict:
    fdr = pd.read_parquet(PROC / "fdr_no_intercept.parquet")
    track_fdr = pd.DataFrame({
        "feature": fdr["feature"],
        "ic_bar": fdr["ic_bar_no_intercept"],
        "bh_rejected": fdr["bh_rejected_no_intercept"],
        "bhy_rejected": fdr["bhy_rejected_no_intercept"],
    })
    shap = pd.read_parquet(PROC / "shap_summary_no_intercept.parquet")
    shap = shap.loc[shap["track"] == "track_a"].groupby("feature")["mean_abs_shap"].mean()

    feats = sp.selected_features("bh", track_fdr)
    weights = sp.signal_weights(feats, "shap", track_fdr, shap)
    log(f"BH-selected under the intercept-free target ({len(feats)}):")
    log(weights.sort_values(key=abs, ascending=False).round(4).to_string())

    feat_df = pd.read_parquet(sp.FEAT_PATH)
    ohlcv = pd.read_parquet(sp.OHLCV_PATH)
    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    panel = books.load_market_panel(ohlcv, tickers, sp.IS_START, sp.IS_END)
    cost = sp.COST_SETTINGS[0]
    sim = PortfolioSimulator(config_path=str(sp.CFG_PATH), spread_bps=cost["spread_bps"],
                             impact_coeff=cost["impact_coeff"])
    book = books.composite_book(feat_df, weights, panel, sim, rebal_freq=5,
                                start=sp.IS_START, end=sp.IS_END)
    r = book["net_pnl"].to_numpy(dtype=float)
    out = {"n_features": len(feats), "features": sorted(feats),
           "is_net_sharpe": float(np.sqrt(252) * r.mean() / r.std(ddof=1)),
           "is_net_ann_return": float(252 * r.mean()), "T": int(len(r))}
    for col in book.columns:
        if "gross" in col and "pnl" in col:
            g = book[col].to_numpy(dtype=float)
            out["is_gross_sharpe"] = float(np.sqrt(252) * g.mean() / g.std(ddof=1))
    out["dsr_n54"] = deflated_sharpe(r, 54)["dsr"]
    log(f"\nIS net Sharpe (intercept-free target recipe) = {out['is_net_sharpe']:+.4f}  "
        f"(deployed +0.1875)   DSR(N=54)={out['dsr_n54']:.4f}")

    for k in ("n_features", "is_net_sharpe", "is_net_ann_return", "dsr_n54"):
        manifest.record(f"{NS}.composite.{k}", out[k], stage="backtest", track="A",
                        meta={"recipe": "BH x sign(IC) x SHAP, weekly, base costs, IS 2013-2021",
                              "features": out["features"]})
    return out


if __name__ == "__main__":
    main()
