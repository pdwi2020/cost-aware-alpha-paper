"""Capacity sweep for the deployed Track A composite (IS 2013-2021).

R1-7c: the old table reported one drag figure per AUM, of which about 78 bps a
year is the constant 3 bp half-spread, so the capacity discussion rested on a
few bps of impact, with borrow set to zero. This sweep reports, for each AUM:

  * the base-constants book (spread 3 bps, eta 0.10, borrow 0), with the
    annual cost drag split into half-spread, impact and borrow (bps/yr);
  * the same book with the tiered borrow schedule switched on
    (``cost_calibration.borrow_bps_matrix``: 25 bps general collateral, 300 bps
    hard-to-borrow, assigned by the lagged observable proxy);
  * an impact-coefficient sensitivity over ``cost_calibration.IMPACT_GRID``
    (borrow on), so the AUM dependence can be read at each plausible eta.

The book is the deployed one (BH-selected features, SHAP weights, weekly
rebalancing), built exactly as in run_cost_scenarios.py. Positions do not
depend on AUM, eta or borrow, so they are built once and only
``simulate_pnl`` is repeated. IS window only; the 2025 validation window is never read.

Decomposition: drag_bps_yr = mean(daily cost component) * 252 * 1e4, so
spread + impact + borrow = total drag exactly (checked at run time).

Outputs: data/processed/aum_sweep.parquet and the manifest keys
``backtest.track_a.capacity.*``, ``.capacity_borrow.*``, ``.capacity_eta.*``.

Run:    python3 -u src/backtest/run_aum_sweep.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest import books  # noqa: E402
from src.backtest.cost_calibration import (  # noqa: E402
    BORROW_GC_BPS, BORROW_HTB_BPS, IMPACT_GRID, borrow_bps_matrix)
from src.backtest.generate_signals import generate_composite_signal  # noqa: E402
from src.backtest.portfolio import PortfolioSimulator, build_positions_screen0  # noqa: E402
from src.fdr.run_pbo_selection_path import selected_features, signal_weights  # noqa: E402

AUM_LEVELS = {"10M": 1e7, "50M": 5e7, "100M": 1e8, "500M": 5e8}
BASE_SPREAD = 3.0
BASE_IMPACT = 0.10
REBAL_FREQ = 5            # weekly, the deployed configuration
RULE, WEIGHTING = "bh", "shap"
TRACK = "track_a"
IS_START, IS_END = "2013-01-01", "2021-12-31"
TRADING_DAYS = 252

FEAT_PATH = ROOT / "data" / "processed" / "features_all.parquet"
OHLCV_PATH = ROOT / "data" / "processed" / "daily_ohlcv_v3.parquet"
FDR_PATH = ROOT / "data" / "processed" / "fdr_results.parquet"
SHAP_PATH = ROOT / "data" / "processed" / "shap_summary.parquet"
CFG_PATH = ROOT / "configs" / "backtest.yaml"
OUT = ROOT / "data" / "processed" / "aum_sweep.parquet"


def eta_tag(eta: float) -> str:
    """0.142 -> '0p142' (manifest keys are dot-namespaced)."""
    return f"{eta:g}".replace(".", "p")


def drag_components(pnl: pd.DataFrame) -> dict:
    """Annual drag in bps split into its three components (they sum to the total)."""
    scale = TRADING_DAYS * 10_000.0
    out = {
        "spread_bps_yr": float(pnl["spread_cost"].mean() * scale),
        "impact_bps_yr": float(pnl["impact_cost"].mean() * scale),
        "borrow_bps_yr": float(pnl["borrow_cost"].mean() * scale),
        "drag_bps_yr": float(pnl["total_cost"].mean() * scale),
    }
    parts = out["spread_bps_yr"] + out["impact_bps_yr"] + out["borrow_bps_yr"]
    if abs(parts - out["drag_bps_yr"]) > 1e-6:
        raise AssertionError(f"drag components {parts} != total {out['drag_bps_yr']}")
    return out


def build_deployed_positions(feat_df, ohlcv, sim):
    fdr = pd.read_parquet(FDR_PATH)
    track_fdr = fdr[fdr["track"] == TRACK].copy()
    shap_df = pd.read_parquet(SHAP_PATH)
    shap_summary = (shap_df[shap_df["track"] == TRACK]
                    .groupby("feature")["mean_abs_shap"].mean())
    feats = selected_features(RULE, track_fdr)
    weights = signal_weights(feats, WEIGHTING, track_fdr, shap_summary)

    tickers = sorted(feat_df.index.get_level_values("ticker").unique())
    returns, sigma, adv = books.load_market_panel(ohlcv, tickers, IS_START, IS_END)
    raw = generate_composite_signal(feat_df, weights, IS_START, IS_END)
    positions = build_positions_screen0(raw, feat_df, sim, REBAL_FREQ)
    positions = positions.reindex(index=returns.index, columns=returns.columns).fillna(0.0)
    return positions, (returns, sigma, adv), feats


def main():
    print("=== Capacity sweep: deployed Track A composite, IS 2013-2021 ===\n", flush=True)
    t0 = time.time()
    from src.data.lean_load import load_features_lean

    feat_df = load_features_lean(FEAT_PATH)
    feat_df.index = feat_df.index.set_levels(
        [feat_df.index.levels[0], pd.to_datetime(feat_df.index.levels[1])])
    ohlcv = pd.read_parquet(OHLCV_PATH)

    sim = PortfolioSimulator(config_path=str(CFG_PATH), spread_bps=BASE_SPREAD,
                             impact_coeff=BASE_IMPACT)
    positions, (returns, sigma, adv), feats = build_deployed_positions(feat_df, ohlcv, sim)
    print(f"  deployed book: {RULE}/{WEIGHTING}/rebal={REBAL_FREQ}, {len(feats)} features",
          flush=True)

    borrow, borrow_diag = borrow_bps_matrix(ohlcv, adv, gc_bps=BORROW_GC_BPS,
                                            htb_bps=BORROW_HTB_BPS)
    print(f"  borrow: {borrow_diag['pct_cells_htb']}% of stock-days hard to borrow", flush=True)
    min_adv = sim.cfg.get("min_adv_dollars", 1e6)

    def run(aum, eta, borrow_matrix):
        sim.impact_coeff = eta
        pnl = sim.simulate_pnl(positions, returns, vol=sigma, adv_dollars=adv,
                               aum_dollars=aum, min_adv_dollars=min_adv,
                               borrow_bps_matrix=borrow_matrix)
        pnl = pnl.loc[pd.Timestamp(IS_START):pd.Timestamp(IS_END)]
        m = sim.compute_metrics(pnl)
        return {**drag_components(pnl),
                "gross_sharpe": float(m["gross_pnl_sharpe"]),
                "net_sharpe": float(m["net_pnl_sharpe"]),
                "net_annual": float(m["net_pnl_annual"]),
                "annual_turnover": float(m["annual_turnover"]),
                "n_days": int(len(pnl))}

    rows = []
    meta = {"window": f"{IS_START}..{IS_END}", "rebal_freq": REBAL_FREQ,
            "book": f"{RULE}/{WEIGHTING}", "spread_bps": BASE_SPREAD}
    ns = f"backtest.{TRACK}"

    def put(key, value, **extra):
        manifest.record(key, float(value), stage="backtest", track="A",
                        meta={**meta, **extra})

    for label, aum in AUM_LEVELS.items():
        base = run(aum, BASE_IMPACT, None)
        with_b = run(aum, BASE_IMPACT, borrow)
        rows.append({"aum": label, "variant": "base_no_borrow", "eta": BASE_IMPACT, **base})
        rows.append({"aum": label, "variant": "borrow_on", "eta": BASE_IMPACT, **with_b})
        tag = f"aum_{label}"
        for k in ("gross_sharpe", "net_sharpe", "net_annual", "annual_turnover",
                  "spread_bps_yr", "impact_bps_yr", "borrow_bps_yr"):
            put(f"{ns}.capacity.{tag}.{k}", base[k], eta=BASE_IMPACT, borrow="off")
        put(f"{ns}.capacity.{tag}.cost_drag_bps", base["drag_bps_yr"],
            eta=BASE_IMPACT, borrow="off")
        for k in ("net_sharpe", "net_annual", "spread_bps_yr", "impact_bps_yr",
                  "borrow_bps_yr"):
            put(f"{ns}.capacity_borrow.{tag}.{k}", with_b[k], eta=BASE_IMPACT,
                borrow=f"{BORROW_GC_BPS:.0f} GC / {BORROW_HTB_BPS:.0f} HTB")
        put(f"{ns}.capacity_borrow.{tag}.cost_drag_bps", with_b["drag_bps_yr"],
            eta=BASE_IMPACT, borrow=f"{BORROW_GC_BPS:.0f} GC / {BORROW_HTB_BPS:.0f} HTB")
        print(f"  AUM ${label:>4}: net SR {base['net_sharpe']:+.3f} "
              f"(drag {base['drag_bps_yr']:.1f} = spread {base['spread_bps_yr']:.1f} + "
              f"impact {base['impact_bps_yr']:.1f} + borrow {base['borrow_bps_yr']:.1f}) | "
              f"borrow on: net SR {with_b['net_sharpe']:+.3f}, borrow "
              f"{with_b['borrow_bps_yr']:.1f}, drag {with_b['drag_bps_yr']:.1f}", flush=True)

        for eta in IMPACT_GRID:
            r = run(aum, eta, borrow)
            rows.append({"aum": label, "variant": "eta_grid_borrow_on", "eta": eta, **r})
            for k in ("net_sharpe", "net_annual", "impact_bps_yr"):
                put(f"{ns}.capacity_eta.eta_{eta_tag(eta)}.{tag}.{k}", r[k],
                    eta=eta, borrow="on")
            put(f"{ns}.capacity_eta.eta_{eta_tag(eta)}.{tag}.cost_drag_bps",
                r["drag_bps_yr"], eta=eta, borrow="on")

    pct_htb = borrow_diag["pct_cells_htb"]
    put(f"{ns}.capacity_borrow.pct_cells_htb", pct_htb)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT, index=False)
    print(f"\nWrote {OUT}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
