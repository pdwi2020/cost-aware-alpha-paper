"""Walk-forward strategy optimisation (Reviewer 3, Comments 1 and 4).

Seven cross-sectional long-short strategies (RSI, SMA and EMA crossovers, MACD,
momentum, reversal and the CAVAL Track A composite) each get a 12-configuration
grid. In every calendar window of W in {1, 2, 6} months the configuration that
is best under one of four objectives (net return, Sharpe, win rate, MaxDD) is
chosen from that window's net P&L alone and held through the next window. The
stitched out-of-sample books are compared on net performance, stability and
bootstrap tests. Design, written before any result existed:
paper/submission/RINENG_R2/wf_strategy_opt_design.md.

Universe, Screen 0, position rule, cost model and simulator are those of every
other book in the paper. Books run 2014-01-02 to 2025-07-31; the pre-committed
test window (2025-08-01 onward) is not used.

    python3 -u src/backtest/run_wf_strategy_opt.py [--no-manifest] [--n-boot 2000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.features.xs_standardise import winsorise_zscore_wide  # noqa: E402
from src.fdr.run_fdr import stationary_bootstrap_indices  # noqa: E402

PANEL_START = "2012-01-01"       # indicator warm-up (12-month momentum needs 273 days)
BOOK_START = "2014-01-01"        # first year with a walk-forward CAVAL selection
BOOK_END = "2025-07-31"          # last day before the pre-committed test window
SPAN_START = "2014-07-01"        # common evaluation span for W = 1, 2, 6
SPAN_END = "2025-06-30"
BASE_MONTH = (2014, 1)           # windows are counted from January 2014
WINDOWS_MONTHS = (1, 2, 6)
REBAL_FREQS = (1, 5, 21)
OBJECTIVES = ("net_return", "sharpe", "win_rate", "max_dd")
BOOT_BLOCK = 10                  # mean block length, as in the OOS inference tables
SEED = 20261208
CAVAL_FROZEN_FROM = 2022         # IS ends 2021: the selection is frozen from here

STRATEGIES: dict[str, list[dict]] = {
    "RSI": [{"n": n} for n in (5, 9, 14, 21)],
    "SMA": [{"fast": f, "slow": s} for f, s in ((5, 20), (10, 50), (20, 100), (50, 200))],
    "EMA": [{"fast": f, "slow": s} for f, s in ((5, 20), (10, 50), (20, 100), (50, 200))],
    "MACD": [{"fast": f, "slow": s, "signal": g}
             for f, s, g in ((12, 26, 9), (8, 17, 9), (5, 35, 5), (19, 39, 9))],
    "Momentum": [{"months": j} for j in (3, 6, 9, 12)],
    "Reversal": [{"days": d} for d in (1, 5, 10, 21)],
    "CAVAL": [{"rule": r, "weighting": w} for r in ("bh", "bhy") for w in ("shap", "equal")],
}
BENCHMARK = "CAVAL"

OUT_DIR = ROOT / "data" / "processed"
OUT_CONFIG_PNL = OUT_DIR / "wf_strategy_opt_config_pnl.parquet"
OUT_OOS_PNL = OUT_DIR / "wf_strategy_opt_oos_pnl.parquet"
OUT_SELECTION = OUT_DIR / "wf_strategy_opt_selection.parquet"
OUT_METRICS = OUT_DIR / "wf_strategy_opt_metrics.parquet"
OUT_TESTS = OUT_DIR / "wf_strategy_opt_tests.parquet"
OUT_JSON = ROOT / "results" / "staging" / "wf_strategy_opt.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def config_label(strategy: str, setting: dict, rebal: int) -> str:
    return f"{strategy}|" + ",".join(f"{k}={v}" for k, v in setting.items()) + f"|rebal={rebal}"


def configs(strategy: str) -> list[tuple[dict, int]]:
    """Grid order: setting-major, then rebalancing frequency (ties go to the first)."""
    return [(s, r) for s in STRATEGIES[strategy] for r in REBAL_FREQS]


# ---------------------------------------------------------------------------
# Indicators: every value at date t uses prices up to and including t only
# ---------------------------------------------------------------------------

def total_return_index(returns: pd.DataFrame) -> pd.DataFrame:
    """Price index from the panel's daily returns; NaN where a name has no return."""
    idx = (1.0 + returns.fillna(0.0)).cumprod()
    return idx.where(returns.notna())


def _ema(px: pd.DataFrame, span: int) -> pd.DataFrame:
    return px.ewm(span=span, adjust=False, min_periods=span).mean()


def indicator(strategy: str, px: pd.DataFrame, s: dict) -> pd.DataFrame:
    """Raw signal for one technical strategy (higher = long)."""
    if strategy == "RSI":
        delta = px.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / s["n"], adjust=False, min_periods=s["n"]).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / s["n"], adjust=False,
                                             min_periods=s["n"]).mean()
        rsi = 100.0 - 100.0 / (1.0 + gain / loss)
        rsi = rsi.where(loss > 0, 100.0).where(gain.notna() & loss.notna())
        return 50.0 - rsi
    if strategy == "SMA":
        fast = px.rolling(s["fast"], min_periods=s["fast"]).mean()
        slow = px.rolling(s["slow"], min_periods=s["slow"]).mean()
        return fast / slow - 1.0
    if strategy == "EMA":
        return _ema(px, s["fast"]) / _ema(px, s["slow"]) - 1.0
    if strategy == "MACD":
        macd = _ema(px, s["fast"]) - _ema(px, s["slow"])
        line = macd.ewm(span=s["signal"], adjust=False, min_periods=s["signal"]).mean()
        return (macd - line) / px
    if strategy == "Momentum":
        return px.shift(21) / px.shift(21 * s["months"]) - 1.0
    if strategy == "Reversal":
        return -(px / px.shift(s["days"]) - 1.0)
    raise ValueError(f"not a technical strategy: {strategy}")


# ---------------------------------------------------------------------------
# Windows, objectives and selection
# ---------------------------------------------------------------------------

def window_ids(dates: pd.DatetimeIndex, months: int) -> np.ndarray:
    """Calendar window of each date: consecutive blocks of ``months`` from BASE_MONTH."""
    m = (dates.year - BASE_MONTH[0]) * 12 + (dates.month - BASE_MONTH[1])
    return np.asarray(m // months)


def objective(x: np.ndarray, name: str) -> float:
    """Score one configuration's daily net P&L inside one window (higher is better)."""
    if name == "net_return":
        return float(x.sum())
    if name == "sharpe":
        sd = x.std(ddof=1) if len(x) > 1 else 0.0
        return float(x.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    if name == "win_rate":
        return float((x > 0).mean())
    if name == "max_dd":
        equity = np.concatenate([[0.0], np.cumsum(x)])
        return -float((np.maximum.accumulate(equity) - equity).max())
    raise ValueError(name)


def select_configs(pnl: pd.DataFrame, months: int, obj: str) -> pd.Series:
    """Configuration to hold in each window, chosen on the previous window only.

    ``pnl`` is date x configuration daily net P&L, columns in grid order. The
    result maps window id k+1 -> the column that scored best in window k.
    """
    wid = window_ids(pnl.index, months)
    chosen = {}
    for k in np.unique(wid)[:-1]:
        block = pnl.to_numpy()[wid == k]
        scores = [objective(block[:, j], obj) for j in range(block.shape[1])]
        chosen[int(k) + 1] = pnl.columns[int(np.argmax(scores))]   # argmax: first on ties
    return pd.Series(chosen, name="config")


def stitch_positions(positions: dict[str, pd.DataFrame], selection: pd.Series,
                     months: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Positions of the selected configuration in each window, on ``index``."""
    wid = window_ids(index, months)
    cols = next(iter(positions.values())).columns
    out = pd.DataFrame(0.0, index=index, columns=cols)
    for k, cfg in selection.items():
        rows = wid == k
        if rows.any():
            out.loc[rows] = positions[cfg].reindex(index=index[rows], columns=cols).fillna(0.0).to_numpy()
    return out


def rank_persistence(pnl: pd.DataFrame, months: int, obj: str) -> float:
    """Mean Spearman correlation of configuration scores in windows k and k+1."""
    wid = window_ids(pnl.index, months)
    ks = np.unique(wid)
    scores = np.array([[objective(pnl.to_numpy()[wid == k][:, j], obj)
                        for j in range(pnl.shape[1])] for k in ks])
    rhos = []
    for a, b in zip(scores[:-1], scores[1:]):
        if np.ptp(a) > 0 and np.ptp(b) > 0:
            rhos.append(spearmanr(a, b).statistic)
    return float(np.mean(rhos)) if rhos else float("nan")


# ---------------------------------------------------------------------------
# Out-of-sample metrics
# ---------------------------------------------------------------------------

def oos_metrics(x: pd.Series, turnover: pd.Series, months: int) -> dict:
    """Net performance and stability of one stitched daily net P&L series."""
    v = x.to_numpy()
    sd = v.std(ddof=1)
    down = np.sqrt(np.mean(np.minimum(v, 0.0) ** 2))
    equity = np.cumprod(1.0 + v)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    max_dd = float(((peak - equity) / peak).max())
    ann = float(v.mean() * 252)
    per_window = x.groupby(window_ids(x.index, months)).sum()
    return {
        "cum_net_return_pct": float((equity[-1] - 1.0) * 100),
        "ann_net_return_pct": ann * 100,
        "win_rate": float((v > 0).mean()),
        "net_sharpe": float(v.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
        "sortino": float(v.mean() / down * np.sqrt(252)) if down > 0 else 0.0,
        "max_dd_pct": max_dd * 100,
        "calmar": ann / max_dd if max_dd > 0 else float("nan"),
        "annual_turnover": float(turnover.mean() * 252),
        "pct_windows_positive": float((per_window > 0).mean()),
        "sd_window_return_pct": float(per_window.std(ddof=1) * 100),
        "n_windows": int(len(per_window)),
    }


# ---------------------------------------------------------------------------
# Tests: stationary bootstrap, dates resampled jointly across strategies
# ---------------------------------------------------------------------------

def _sharpe_cols(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=-2, ddof=1)
    return np.where(sd > 0, X.mean(axis=-2) / np.where(sd > 0, sd, 1.0) * np.sqrt(252), 0.0)


def sharpe_diff_tests(R: pd.DataFrame, bench: str, n_boot: int,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Sharpe difference of each column vs ``bench``: bootstrap p and Romano-Wolf p.

    Studentised two-sided statistics t_j = d_j / se_j, se_j the bootstrap sd of
    d_j; Romano-Wolf (2005) stepdown on max |t| controls the family-wise error
    over the comparisons.
    """
    others = [c for c in R.columns if c != bench]
    X = R[others + [bench]].to_numpy()
    T = len(X)
    d = _sharpe_cols(X[:, :-1]) - _sharpe_cols(X[:, [-1]])[0]
    db = np.empty((n_boot, len(others)))
    for start in range(0, n_boot, 250):
        m = min(250, n_boot - start)
        idx = stationary_bootstrap_indices(T, BOOT_BLOCK, m, rng)
        Xb = X[idx]                                    # (m, T, k+1)
        sr = _sharpe_cols(Xb)
        db[start:start + m] = sr[:, :-1] - sr[:, [-1]]
    se = db.std(axis=0, ddof=1)
    t = d / se
    tb = np.abs((db - d) / se)
    p_raw = (1 + (tb >= np.abs(t)).sum(axis=0)) / (1 + n_boot)
    # Romano-Wolf stepdown
    order = np.argsort(-np.abs(t))
    p_rw = np.empty(len(others))
    running = 0.0
    for i, j in enumerate(order):
        active = order[i:]
        pj = (1 + (tb[:, active].max(axis=1) >= abs(t[j])).sum()) / (1 + n_boot)
        running = max(running, pj)
        p_rw[j] = running
    return pd.DataFrame({"strategy": others, "sr_diff_vs_bench": d, "se": se, "t": t,
                         "p_boot": p_raw, "p_romano_wolf": p_rw})


def spa_test(R: pd.DataFrame, bench: str, n_boot: int, rng: np.random.Generator) -> float:
    """Hansen (2005) SPA_c p-value, H0: no column beats ``bench`` in mean daily net return."""
    others = [c for c in R.columns if c != bench]
    D = R[others].to_numpy() - R[[bench]].to_numpy()          # performance relative to bench
    T = len(D)
    dbar = D.mean(axis=0)
    means = np.empty((n_boot, D.shape[1]))
    for start in range(0, n_boot, 250):
        m = min(250, n_boot - start)
        idx = stationary_bootstrap_indices(T, BOOT_BLOCK, m, rng)
        means[start:start + m] = D[idx].mean(axis=1)
    omega = np.sqrt(T) * means.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.inf)
    t_spa = max(0.0, float(np.max(np.sqrt(T) * dbar / omega)))
    keep = np.sqrt(T) * dbar / omega >= -np.sqrt(2 * np.log(np.log(T)))
    g = np.where(keep, dbar, 0.0)
    z = np.sqrt(T) * (means - g) / omega
    stat_b = np.maximum(0.0, z.max(axis=1))
    return float((1 + (stat_b >= t_spa).sum()) / (1 + n_boot))


# ---------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------

def caval_weights_by_year(dic: pd.DataFrame, shap_by_fold: pd.DataFrame) -> dict:
    """{(rule, weighting): {year: weights}} using only data before each year."""
    from src.fdr import run_pbo_selection_path_wf as wf

    years = range(int(BOOK_START[:4]), int(BOOK_END[:4]) + 1)
    fdr_k, shap_k = {}, {}
    for y in years:
        asof = min(y, CAVAL_FROZEN_FROM)
        if asof not in fdr_k:
            fdr_k[asof] = wf.selection_as_of(dic, asof)
            shap_k[asof] = wf.shap_as_of(shap_by_fold, wf.TRACK, asof)
            log(f"    selection as of {asof}: BH {int(fdr_k[asof].bh_rejected.sum())}"
                f"  BHY {int(fdr_k[asof].bhy_rejected.sum())}")
    out = {}
    for s in STRATEGIES["CAVAL"]:
        key = (s["rule"], s["weighting"])
        out[key] = {y: wf.year_weights(s["rule"], s["weighting"],
                                       fdr_k[min(y, CAVAL_FROZEN_FROM)],
                                       shap_k[min(y, CAVAL_FROZEN_FROM)]) for y in years}
    return out


def strategy_books(strategy, px, feat_df, panel, sim, caval=None):
    """Positions and daily P&L of a strategy's 12 configurations (grid order)."""
    from src.backtest.portfolio import build_positions_screen0

    returns, sigma, adv = panel
    book_idx = returns.loc[BOOK_START:BOOK_END].index
    positions, pnl, turnover = {}, {}, {}
    for setting, rebal in configs(strategy):
        flat = None
        if strategy == "CAVAL":
            from src.fdr.run_pbo_selection_path_wf import composite_signal
            cube, wby = caval
            signal, flat = composite_signal(cube, wby[(setting["rule"], setting["weighting"])],
                                            next(iter(cube.values())).index)
        else:
            raw = indicator(strategy, px, setting).loc[:BOOK_END]
            signal = winsorise_zscore_wide(raw.replace([np.inf, -np.inf], np.nan))
            signal = signal.loc[pd.Timestamp(BOOK_START) - pd.Timedelta(days=10):]
        pos = build_positions_screen0(signal, feat_df, sim, rebal, flat_dates=flat)
        pos = pos.reindex(index=book_idx, columns=returns.columns).fillna(0.0)
        res = sim.simulate_pnl(pos, returns.loc[book_idx], vol=sigma.loc[book_idx],
                               adv_dollars=adv.loc[book_idx],
                               aum_dollars=sim.cfg.get("aum_dollars", 1e8),
                               min_adv_dollars=sim.cfg.get("min_adv_dollars", 1e6))
        label = config_label(strategy, setting, rebal)
        positions[label] = pos
        pnl[label] = res["net_pnl"]
        turnover[label] = res["turnover"]
    return positions, pd.DataFrame(pnl), pd.DataFrame(turnover)


def run(n_boot: int) -> dict:
    from src.backtest import books
    from src.backtest.portfolio import PortfolioSimulator
    from src.data.lean_load import load_features_lean
    from src.fdr import daily_ic
    from src.fdr import run_pbo_selection_path as sp
    from src.fdr.run_pbo_selection_path_wf import build_feature_cube
    from src.features.feature_spec import feature_columns
    import pyarrow.parquet as pq

    t0 = time.time()
    names = pq.read_schema(str(sp.FEAT_PATH)).names
    features = feature_columns(pd.DataFrame(columns=names))
    feat_df = pd.read_parquet(sp.FEAT_PATH, columns=features + ["s0_eligible"])
    ohlcv = pd.read_parquet(sp.OHLCV_PATH)
    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    panel = books.load_market_panel(ohlcv, tickers, PANEL_START, BOOK_END)
    returns, sigma, adv = panel
    cost = sp.COST_SETTINGS[0]
    sim = PortfolioSimulator(config_path=str(sp.CFG_PATH), spread_bps=cost["spread_bps"],
                             impact_coeff=cost["impact_coeff"])
    px = total_return_index(returns)
    log(f"  panel {returns.shape}, {time.time() - t0:.0f}s")

    log("  CAVAL walk-forward selections ...")
    dic = daily_ic.load_or_compute("track_a", lambda: load_features_lean(sp.FEAT_PATH),
                                   features, "target_track_a")
    shap_by_fold = pd.read_parquet(ROOT / "data" / "processed" / "shap_by_fold.parquet")
    wby = caval_weights_by_year(dic, shap_by_fold)
    cube = build_feature_cube(feat_df, features, BOOK_START, BOOK_END)

    span = returns.loc[SPAN_START:SPAN_END].index
    cfg_pnl, oos_pnl, sel_rows, met_rows, persist = [], {}, [], [], {}
    for strategy in STRATEGIES:
        ts = time.time()
        caval = (cube, wby) if strategy == "CAVAL" else None
        positions, pnl, turn = strategy_books(strategy, px, feat_df, panel, sim, caval)
        cfg_pnl.append(pnl)
        for months in WINDOWS_MONTHS:
            for obj in OBJECTIVES:
                sel = select_configs(pnl, months, obj)
                pos = stitch_positions(positions, sel, months, span)
                res = sim.simulate_pnl(pos, returns.loc[span], vol=sigma.loc[span],
                                       adv_dollars=adv.loc[span],
                                       aum_dollars=sim.cfg.get("aum_dollars", 1e8),
                                       min_adv_dollars=sim.cfg.get("min_adv_dollars", 1e6))
                key = f"{strategy}|{months}m|{obj}"
                oos_pnl[key] = res["net_pnl"]
                m = oos_metrics(res["net_pnl"], res["turnover"], months)
                in_span = sel[sel.index.isin(np.unique(window_ids(span, months)))]
                m.update({"strategy": strategy, "window_months": months, "objective": obj,
                          "pct_windows_switching": float((in_span != in_span.shift()).iloc[1:].mean()),
                          "n_trials_per_window": pnl.shape[1]})
                met_rows.append(m)
                sel_rows += [{"strategy": strategy, "window_months": months, "objective": obj,
                              "window": int(k), "config": c} for k, c in sel.items()]
                persist[key] = rank_persistence(pnl, months, obj)
        log(f"  {strategy:<9s} 12 configs + 12 walk-forward paths  {time.time() - ts:.0f}s")

    metrics = pd.DataFrame(met_rows)
    metrics["rank_persistence"] = [persist[f"{r.strategy}|{r.window_months}m|{r.objective}"]
                                   for r in metrics.itertuples()]
    oos = pd.DataFrame(oos_pnl)

    log("  Tests ...")
    rng = np.random.default_rng(SEED)
    test_rows, spa, tau = [], {}, {}
    for months in WINDOWS_MONTHS:
        for obj in OBJECTIVES:
            R = oos[[f"{s}|{months}m|{obj}" for s in STRATEGIES]]
            R.columns = list(STRATEGIES)
            t = sharpe_diff_tests(R, BENCHMARK, n_boot, rng)
            t["window_months"], t["objective"] = months, obj
            test_rows.append(t)
            spa[f"{months}m|{obj}"] = spa_test(R, BENCHMARK, n_boot, rng)
        sub = metrics[metrics.window_months == months].pivot(index="strategy", columns="objective",
                                                             values="net_sharpe")
        tau[f"{months}m"] = {f"{a}~{b}": float(kendalltau(sub[a], sub[b]).statistic)
                             for a, b in combinations(OBJECTIVES, 2)}
    tests = pd.concat(test_rows, ignore_index=True)

    pd.concat(cfg_pnl, axis=1).to_parquet(OUT_CONFIG_PNL)
    oos.to_parquet(OUT_OOS_PNL)
    pd.DataFrame(sel_rows).to_parquet(OUT_SELECTION, index=False)
    metrics.to_parquet(OUT_METRICS, index=False)
    tests.to_parquet(OUT_TESTS, index=False)
    summary = {"span": [SPAN_START, SPAN_END], "n_boot": n_boot, "boot_block": BOOT_BLOCK,
               "seed": SEED, "trials_per_window": 12, "spa_p": spa, "kendall_tau": tau,
               "elapsed_s": round(time.time() - t0, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    log(f"  done in {time.time() - t0:.0f}s")
    return {"metrics": metrics, "tests": tests, "summary": summary}


def record(out: dict) -> None:
    """Headline keys only; the full grid is in the generated tables."""
    from src import manifest

    def put(key, value, source):
        manifest.record(key, float(value), stage="wf_strategy_opt", track="A",
                        meta={"source": source})

    for r in out["metrics"].itertuples():
        stem = f"wfopt.w{r.window_months}m.{r.objective}.{r.strategy.lower()}"
        for col in ("net_sharpe", "cum_net_return_pct", "max_dd_pct", "win_rate",
                    "pct_windows_positive"):
            put(f"{stem}.{col}", getattr(r, col), OUT_METRICS.name)
    for r in out["tests"].itertuples():
        stem = f"wfopt.w{r.window_months}m.{r.objective}.{r.strategy.lower()}"
        put(f"{stem}.sr_diff_vs_caval", r.sr_diff_vs_bench, OUT_TESTS.name)
        put(f"{stem}.p_romano_wolf", r.p_romano_wolf, OUT_TESTS.name)
    for k, p in out["summary"]["spa_p"].items():
        months, obj = k.split("|")
        put(f"wfopt.w{months}.{obj}.spa_p", p, OUT_JSON.name)
    for months, pairs in out["summary"]["kendall_tau"].items():
        put(f"wfopt.w{months}.kendall_tau_mean", np.mean(list(pairs.values())), OUT_JSON.name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    log("=== Walk-forward strategy optimisation (R3 C1, C4) ===")
    out = run(args.n_boot)
    if not args.no_manifest:
        record(out)
        log("  manifest: wfopt.*")


if __name__ == "__main__":
    main()
