"""Power, size and end-to-end controls for TA-FDR (Reviewer 5, point 3).

"0 of 30 features certified" only means something next to what TA-FDR would
have certified had an edge been there. This stage measures that on the same
books, the same test and the same family the TA-FDR stage uses.

1. Power and size in bootstrap worlds
-------------------------------------
The 30 real single-feature books of a track (built exactly as in
``run_ta_fdr.run_ta_fdr_v3_track``: Screen 0, weekly rebalance, the deployed
cost convention) give daily gross P&L g_f and cost c_f on the shared
2013-2021 grid. A WORLD resamples all 30 jointly with one stationary-bootstrap
index path (Politis-Romano, mean block 21) and shifts each gross series so
that the world's net mean is known exactly:

    g_f^w = g_f[idx] - (mean g_f - mean c_f) + delta_f,    c_f^w = c_f[idx]

so E*[mean(g^w) - mean(c^w)] = delta_f. Every feature is a true null at the
boundary of H0 (delta_f = 0, the least favourable null) except the PLANTED
ones, which get delta_f = S * sd(r_net,f) / sqrt(252), i.e. a true annualised
net Sharpe S with the feature's own volatility, turnover, cost, serial and
cross-sectional dependence. TA-FDR is then run on each world as deployed:
recentred joint bootstrap, B draws, p_net, BH and BHY at q = 0.10 over all 30.

The recentred null D_b does not change when a constant is added to a series,
so one set of inner draws per world serves every S and every planted set.
Reported per (track, k planted, S): power (share of planted features
certified), realised FDR (false certifications / max(certifications, 1)), and
under the global null (S = 0 everywhere) the family-wise error rate and the
per-feature size of an unadjusted 5% test.

2. End-to-end controls through the real pipeline (Track A family)
-----------------------------------------------------------------
    negative: N_NOISE Gaussian noise features (iid per stock-day)
    positive: oracle features  lambda * z(5-day forward return) + z(noise)
              for lambda in ORACLE_LAMBDAS; they use the future by construction
              and exist only to show the machinery certifies an edge that is
              there.
Each is turned into a single-feature book by books.single_feature_book and
tested by run_ta_fdr.compute_bootstrap_pvalues together with the 30 real
features (family m = 30 + N_NOISE + len(ORACLE_LAMBDAS)).

Outputs
-------
    data/processed/ta_fdr_power.parquet           per track x k x S
    data/processed/ta_fdr_power_controls.parquet  per control feature
    data/processed/ta_fdr_power_books.parquet     cached real books (resume)
    results/staging/ta_fdr_power.json
    paper/tab_ta_fdr_power.tex
    manifest keys tafdr_power.*

Run
---
    python3 -u src/backtest/run_ta_fdr_power.py          (about 10-15 minutes)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.backtest import books  # noqa: E402
from src.backtest import run_ta_fdr as ta  # noqa: E402
from src.backtest.portfolio import PortfolioSimulator  # noqa: E402
from src.fdr.bh_correction import benjamini_hochberg, bhy_procedure  # noqa: E402
from src.fdr.run_fdr import stationary_bootstrap_indices  # noqa: E402
from src.features.feature_spec import feature_columns  # noqa: E402

S_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
K_PLANTED = (1, 5)
N_WORLDS = 500
B_INNER = 2000            # = the TA-FDR stage (chain step ta_fdr_v3_B2000)
SEED = 20261208
N_NOISE = 10
ORACLE_LAMBDAS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.10)
TRACKS = ("track_a", "track_b")

PROC = ROOT / "data" / "processed"
OUT_POWER = PROC / "ta_fdr_power.parquet"
OUT_CONTROLS = PROC / "ta_fdr_power_controls.parquet"
BOOKS_CACHE = PROC / "ta_fdr_power_books.parquet"
OUT_JSON = ROOT / "results" / "staging" / "ta_fdr_power.json"
OUT_TEX = ROOT / "paper" / "tab_ta_fdr_power.tex"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Pure pieces (unit-tested)
# ---------------------------------------------------------------------------

def resample_means(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(B, m) means of X[idx[b], :] over t, via resample counts.

    Equal to ``X[idx].mean(axis=1)`` without materialising the (B, T, m) array:
    row b's mean is (count_b @ X) / T, count_b[t] = #{s: idx[b, s] = t}.
    """
    B, T = idx.shape
    flat = (idx + T * np.arange(B)[:, None]).ravel()
    counts = np.bincount(flat, minlength=B * T).reshape(B, T).astype(float)
    return counts @ X / T


def p_upper(D_sorted: np.ndarray, t_obs: np.ndarray) -> np.ndarray:
    """(1 + #{b: D_b >= t_j}) / (1 + B) per column j, D sorted along axis 0."""
    B = D_sorted.shape[0]
    exceed = np.array([B - np.searchsorted(D_sorted[:, j], t_obs[j], side="left")
                       for j in range(D_sorted.shape[1])])
    return (1.0 + exceed) / (1.0 + B)


def world(G: np.ndarray, C: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joint resample of the books with every net mean set to exactly zero."""
    shift = G.mean(axis=0) - C.mean(axis=0)
    return G[idx] - shift, C[idx]


def certify(p: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    bh, _ = benjamini_hochberg(p, q=q)
    bhy, _ = bhy_procedure(p, q=q)
    return np.asarray(bh, bool), np.asarray(bhy, bool)


def score_world(Gw: np.ndarray, Cw: np.ndarray, idx_inner: np.ndarray, sd_net: np.ndarray,
                planted_sets: dict, s_grid=S_GRID, q: float = ta.FDR_Q) -> list[dict]:
    """TA-FDR on one world for every (k, S) scenario.

    ``planted_sets`` maps k -> array of planted column indices.
    """
    m = Gw.shape[1]
    D = resample_means(Gw, idx_inner) - Gw.mean(axis=0)          # (B, m)
    D.sort(axis=0)
    t0 = Gw.mean(axis=0) - Cw.mean(axis=0)                        # net mean, delta = 0
    out = []
    p_null = p_upper(D, t0)
    bh, bhy = certify(p_null, q)
    out.append({"k": 0, "S": 0.0, "n_cert_bh": int(bh.sum()), "n_cert_bhy": int(bhy.sum()),
                "n_false_bh": int(bh.sum()), "n_false_bhy": int(bhy.sum()),
                "n_planted_bh": 0, "n_planted_bhy": 0,
                "n_p05": int((p_null < 0.05).sum()), "m": m})
    for k, planted in planted_sets.items():
        for S in s_grid:
            delta = np.zeros(m)
            delta[planted] = S * sd_net[planted] / np.sqrt(252.0)
            p = p_upper(D, t0 + delta)
            bh, bhy = certify(p, q)
            is_pl = np.zeros(m, bool)
            is_pl[planted] = True
            out.append({"k": k, "S": float(S),
                        "n_cert_bh": int(bh.sum()), "n_cert_bhy": int(bhy.sum()),
                        "n_false_bh": int((bh & ~is_pl).sum()),
                        "n_false_bhy": int((bhy & ~is_pl).sum()),
                        "n_planted_bh": int((bh & is_pl).sum()),
                        "n_planted_bhy": int((bhy & is_pl).sum()),
                        "n_p05": int((p[~is_pl] < 0.05).sum()), "m": m})
    return out


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Power, realised FDR and error rates per (track, k, S)."""
    out = []
    for (track, k, S), g in rows.groupby(["track", "k", "S"], sort=True):
        m = int(g["m"].iloc[0])
        r = {"track": track, "k": int(k), "S": float(S), "n_worlds": len(g)}
        for rule in ("bh", "bhy"):
            r[f"power_{rule}"] = float((g[f"n_planted_{rule}"] / k).mean()) if k else np.nan
            r[f"fdr_{rule}"] = float((g[f"n_false_{rule}"]
                                      / g[f"n_cert_{rule}"].clip(lower=1)).mean())
            r[f"fwer_{rule}"] = float((g[f"n_false_{rule}"] > 0).mean())
        r["size_p05"] = float((g["n_p05"] / (m - k)).mean())
        out.append(r)
    return pd.DataFrame(out)


def sharpe_at_power(curve: pd.DataFrame, col: str, level: float) -> float:
    """Smallest S at which power reaches ``level``, linearly interpolated (NaN if never)."""
    c = curve.sort_values("S")
    s, pw = c["S"].to_numpy(), c[col].to_numpy()
    above = np.nonzero(pw >= level)[0]
    if len(above) == 0:
        return float("nan")
    i = above[0]
    if i == 0:
        return float(s[0])
    return float(s[i - 1] + (level - pw[i - 1]) * (s[i] - s[i - 1]) / (pw[i] - pw[i - 1]))


# ---------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------

def _simulator() -> PortfolioSimulator:
    cfg = yaml.safe_load(open(ta.CFG_PATH))
    return PortfolioSimulator(config_path=str(ta.CFG_PATH), spread_bps=cfg["spread_bps"],
                              impact_coeff=cfg["impact_coeff"])


def real_books(feat_df, features, ohlcv, fdr_df, sim, panel) -> pd.DataFrame:
    """Gross P&L and cost of every real single-feature book, both tracks (cached)."""
    # Stale when the data OR the code that turns a feature into a book changes.
    from src.backtest import portfolio
    stamp = max(Path(x).stat().st_mtime for x in (
        ta.FEAT_PATH, ta.FDR_PATH, books.__file__, portfolio.__file__, ta.__file__))
    if BOOKS_CACHE.exists() and BOOKS_CACHE.stat().st_mtime >= stamp:
        log(f"  reusing {BOOKS_CACHE.name}")
        return pd.read_parquet(BOOKS_CACHE)
    cols = {}
    for track in TRACKS:
        signs = ta.orientation_signs(fdr_df, track, features)
        for i, f in enumerate(features):
            bk = books.single_feature_book(feat_df, f, signs[f], panel, sim,
                                           rebal_freq=ta.REBAL_FREQ,
                                           start=ta.IS_START, end=ta.IS_END)
            cols[f"{track}|{f}|gross"] = bk["gross_pnl"]
            cols[f"{track}|{f}|cost"] = bk["total_cost"]
            if (i + 1) % 10 == 0:
                log(f"    {track}: {i + 1}/{len(features)} books")
    out = pd.DataFrame(cols)
    out.to_parquet(BOOKS_CACHE)
    return out


def check_against_stage(bk: pd.DataFrame, features: list[str]) -> None:
    """The cached books must be the TA-FDR stage's books (same mean net return)."""
    stage = pd.read_parquet(ta.OUT_TAFDR_V3).set_index(["track", "feature"])
    worst = 0.0
    for track in TRACKS:
        for f in features:
            mine = bk[f"{track}|{f}|gross"].mean() - bk[f"{track}|{f}|cost"].mean()
            worst = max(worst, abs(mine - stage.loc[(track, f), "mean_net"]))
    if worst > 1e-12:
        raise AssertionError(f"books differ from the TA-FDR stage (max |dT_obs| = {worst:.3e})")
    log(f"  books match the TA-FDR stage (max |dT_obs| = {worst:.1e})")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def run_worlds(bk: pd.DataFrame, features: list[str], n_worlds: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for track in TRACKS:
        G = np.column_stack([bk[f"{track}|{f}|gross"].to_numpy() for f in features])
        C = np.column_stack([bk[f"{track}|{f}|cost"].to_numpy() for f in features])
        sd_net = (G - C).std(axis=0, ddof=1)
        T, m = G.shape
        t0 = time.time()
        for w in range(n_worlds):
            idx_outer = stationary_bootstrap_indices(T, ta.BLOCK_LEN, 1, rng)[0]
            Gw, Cw = world(G, C, idx_outer)
            idx_inner = stationary_bootstrap_indices(T, ta.BLOCK_LEN, B_INNER, rng)
            planted = {1: np.array([w % m]), 5: rng.choice(m, size=5, replace=False)}
            for r in score_world(Gw, Cw, idx_inner, sd_net, planted):
                rows.append({"track": track, "world": w, **r})
            if (w + 1) % 100 == 0:
                log(f"    {track}: {w + 1}/{n_worlds} worlds ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def run_controls(feat_df, features, bk, fdr_df, sim, panel, seed: int) -> pd.DataFrame:
    """Noise and oracle features through the real pipeline, in the Track A family."""
    rng = np.random.default_rng(seed + 1)
    target = feat_df["target_track_b"]
    z = lambda s: s.groupby(level="date").transform(lambda x: (x - x.mean()) / x.std())
    zt = z(target)
    extra, meta = {}, {}
    for i in range(N_NOISE):
        name = f"_noise_{i:02d}"
        extra[name] = pd.Series(rng.standard_normal(len(feat_df)), index=feat_df.index)
        meta[name] = ("negative", np.nan)
    for lam in ORACLE_LAMBDAS:
        name = f"_oracle_{lam:g}"
        noise = z(pd.Series(rng.standard_normal(len(feat_df)), index=feat_df.index))
        extra[name] = lam * zt.fillna(0.0) + noise
        meta[name] = ("positive", lam)
    ctl_df = feat_df[["s0_eligible"]].join(pd.DataFrame(extra))
    gross, cost = {}, {}
    for f in features:
        gross[f] = bk[f"track_a|{f}|gross"].to_numpy()
        cost[f] = bk[f"track_a|{f}|cost"].to_numpy()
    nets = {}
    for name in extra:
        b = books.single_feature_book(ctl_df, name, 1.0, panel, sim, rebal_freq=ta.REBAL_FREQ,
                                      start=ta.IS_START, end=ta.IS_END)
        gross[name], cost[name] = b["gross_pnl"].to_numpy(), b["total_cost"].to_numpy()
        nets[name] = sim.compute_metrics(b)["net_pnl_sharpe"]
    res = ta.compute_bootstrap_pvalues(gross, cost, B=B_INNER, block_length=ta.BLOCK_LEN,
                                       rng=np.random.default_rng(seed + 2))
    bh, bhy = certify(res["p_net"].to_numpy(), ta.FDR_Q)
    res = res.assign(bh=bh, bhy=bhy)
    out = res.loc[list(extra)].reset_index(names="feature")
    out["kind"] = [meta[f][0] for f in out["feature"]]
    out["lambda"] = [meta[f][1] for f in out["feature"]]
    out["net_sharpe"] = [nets[f] for f in out["feature"]]
    out["family_m"] = len(gross)
    out["real_certified_bh"] = int(res.loc[features, "bh"].sum())
    return out[["feature", "kind", "lambda", "net_sharpe", "p_net", "bh", "bhy",
                "family_m", "real_certified_bh"]]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_tex(summ: pd.DataFrame, s50: dict, s80: dict) -> str:
    a = summ[(summ.track == "track_a") & (summ.k == 1)].set_index("S")
    a5 = summ[(summ.track == "track_a") & (summ.k == 5)].set_index("S")
    b = summ[(summ.track == "track_b") & (summ.k == 1)].set_index("S")
    g = summ[(summ.k == 0)].set_index("track")
    rows = [f"{S:.2f} & {a.loc[S, 'power_bh']:.2f} & {a.loc[S, 'power_bhy']:.2f} & "
            f"{a5.loc[S, 'power_bh']:.2f} & {a5.loc[S, 'fdr_bh']:.3f} & "
            f"{b.loc[S, 'power_bh']:.2f} \\\\" for S in a.index if S > 0]
    n = int(g["n_worlds"].iloc[0])
    return "\n".join([
        "% AUTO-GENERATED by src/backtest/run_ta_fdr_power.py -- DO NOT EDIT",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Power of TA-FDR ($q=0.10$, $B=%d$, 30 features) in %d bootstrap "
        r"worlds built from the real single-feature books, with $k$ planted features of "
        r"true annualised net Sharpe $S$ and every other feature at the boundary of "
        r"$H_0$. Global null ($S=0$): family-wise error %.3f (Track~A) and %.3f "
        r"(Track~B) under BH; unadjusted 5\%% size %.3f and %.3f. With one planted "
        r"feature, BH reaches 50\%% power at $S=%.2f$ and 80\%% at $S=%.2f$ (Track~A).}"
        % (B_INNER, n, g.loc["track_a", "fwer_bh"], g.loc["track_b", "fwer_bh"],
           g.loc["track_a", "size_p05"], g.loc["track_b", "size_p05"],
           s50["track_a"], s80["track_a"]),
        r"\label{tab:ta_fdr_power}",
        r"\begin{tabular}{rccccc}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Track~A} & Track~B \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}",
        r"$S$ & BH, $k=1$ & BHY, $k=1$ & BH, $k=5$ & FDR, $k=5$ & BH, $k=1$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])


def record(summ: pd.DataFrame, controls: pd.DataFrame, s50: dict, s80: dict) -> None:
    meta = {"B": B_INNER, "n_worlds": N_WORLDS, "q": ta.FDR_Q, "seed": SEED,
            "source": "src/backtest/run_ta_fdr_power.py"}
    for r in summ.itertuples():
        t = r.track.split("_")[1].upper()
        if r.k == 0:
            ns = f"tafdr_power.{r.track}.global_null"
            for f in ("fwer_bh", "fwer_bhy", "size_p05"):
                manifest.record(f"{ns}.{f}", float(getattr(r, f)), stage="tafdr_power",
                                track=t, meta=meta)
            continue
        ns = f"tafdr_power.{r.track}.k{r.k}.s{str(r.S).replace('.', 'p')}"
        for f in ("power_bh", "power_bhy", "fdr_bh", "fdr_bhy"):
            manifest.record(f"{ns}.{f}", float(getattr(r, f)), stage="tafdr_power", track=t)
    for track in TRACKS:
        t = track.split("_")[1].upper()
        manifest.record(f"tafdr_power.{track}.k1.sharpe_power50_bh", s50[track],
                        stage="tafdr_power", track=t, meta=meta)
        manifest.record(f"tafdr_power.{track}.k1.sharpe_power80_bh", s80[track],
                        stage="tafdr_power", track=t, meta=meta)
    for r in controls.itertuples():
        ns = f"tafdr_power.controls.{r.feature.strip('_')}"
        manifest.record(f"{ns}.net_sharpe", float(r.net_sharpe), stage="tafdr_power", track="A")
        manifest.record(f"{ns}.p_net", float(r.p_net), stage="tafdr_power", track="A")
        manifest.record(f"{ns}.certified_bh", bool(r.bh), stage="tafdr_power", track="A")
    neg = controls[controls.kind == "negative"]
    manifest.record("tafdr_power.controls.noise_certified_bh", int(neg["bh"].sum()),
                    stage="tafdr_power", track="A", meta={"n_noise": len(neg)})


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-worlds", type=int, default=N_WORLDS)
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()

    import pyarrow.parquet as pq
    features = feature_columns(pd.DataFrame(columns=pq.read_schema(str(ta.FEAT_PATH)).names))
    log(f"=== TA-FDR power study: {len(features)} features, {args.n_worlds} worlds/track, "
        f"B={B_INNER} ===")
    feat_df = pd.read_parquet(ta.FEAT_PATH, columns=features + ["s0_eligible", "target_track_b"])
    ohlcv = pd.read_parquet(ta.OHLCV_PATH)
    fdr_df = pd.read_parquet(ta.FDR_PATH)
    sim = _simulator()
    tickers = feat_df.index.get_level_values("ticker").unique().tolist()
    panel = books.load_market_panel(ohlcv, tickers, ta.IS_START, ta.IS_END)

    log("  real single-feature books ...")
    bk = real_books(feat_df, features, ohlcv, fdr_df, sim, panel)
    check_against_stage(bk, features)

    log("  bootstrap worlds ...")
    rows = run_worlds(bk, features, args.n_worlds, SEED)
    summ = summarise(rows)
    s50, s80 = {}, {}
    for track in TRACKS:
        curve = summ[(summ.track == track) & (summ.k == 1)]
        s50[track] = sharpe_at_power(curve, "power_bh", 0.5)
        s80[track] = sharpe_at_power(curve, "power_bh", 0.8)

    log("  end-to-end controls ...")
    controls = run_controls(feat_df, features, bk, fdr_df, sim, panel, SEED)

    summ.to_parquet(OUT_POWER, index=False)
    controls.to_parquet(OUT_CONTROLS, index=False)
    OUT_TEX.write_text(format_tex(summ, s50, s80))
    payload = {"B": B_INNER, "n_worlds": args.n_worlds, "q": ta.FDR_Q, "s_grid": list(S_GRID),
               "sharpe_power50_bh_k1": s50, "sharpe_power80_bh_k1": s80,
               "summary": summ.to_dict(orient="records"),
               "controls": controls.to_dict(orient="records"),
               "elapsed_seconds": time.time() - t0}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    if not args.no_manifest and args.n_worlds == N_WORLDS:
        record(summ, controls, s50, s80)

    pd.set_option("display.width", 160)
    log("\n" + summ.round(3).to_string(index=False))
    log("\n" + controls.round(4).to_string(index=False))
    log(f"\nS at 50% / 80% BH power (k=1): " +
        ", ".join(f"{t} {s50[t]:.2f} / {s80[t]:.2f}" for t in TRACKS))
    log(f"Total elapsed: {time.time() - t0:.0f}s")
    return payload


if __name__ == "__main__":
    main()
