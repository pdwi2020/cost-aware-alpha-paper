"""Generate all paper figures from the rebuilt pipeline's data and manifest.

Every number drawn on a figure is read from the data files or the results
manifest at render time; none is typed here.

Figures:
  1. Track A cumulative P&L, validation window 2025 (holdout_pnl_track_a.parquet)
  2. Track A cost sensitivity heatmap: IS net Sharpe vs spread and impact
     (backtest_sensitivity.parquet)
  3. Conformal coverage per fold, Track A only (supplement)
  4. Track A net Sharpe across the IS and validation windows (manifest)
  5. Track A signal IC decay by holding period (ic_by_fold ensemble IC + OHLCV)
  6. Track A SHAP feature importance, BH-significant features highlighted
  7. Regime-signal net SR bar chart (reads pre-computed regime_signal_results.parquet)

Run:
    python3 -m src.figures.make_figures
"""

import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Submission copies go here (PDF + 600-dpi PNG + SVG, journal-named)
PAPER_DIR = ROOT / "paper"
SUBM_DIR = PAPER_DIR / "figures_submission"
SUBM_DIR.mkdir(parents=True, exist_ok=True)

PROC = ROOT / "data" / "processed"

# Mapping: figure stem → submission base name (no extension)
SUBM_NAMES = {
    "fig1_cumulative_pnl":    "Fig1_CumulativePnL",
    "fig2_sensitivity_heatmap": "Fig2_Sensitivity",
    "fig3_conformal_coverage":  "Fig3_ConformalCoverage",
    "fig4_is_oos_comparison":   "Fig4_ISOOS",
    "fig5_signal_decay":        "Fig5_SignalDecay",
    "fig6_shap_importance":     "Fig6_SHAP",
    "fig7_regime_signal":       "Fig7_RegimeSignal",
}


def save_all_formats(fig, stem: str, outdir: Path = FIG_DIR):
    """Save figure as PDF (vector), 600-dpi PNG, and SVG in outdir.

    Also writes submission-named copies (PDF + PNG + SVG) to SUBM_DIR if the
    stem is in SUBM_NAMES.  The canonical PNG at dpi=600 in outdir preserves
    the existing filename so paper/main.tex references continue to resolve.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # --- Primary output dir ---
    png_path = outdir / f"{stem}.png"
    pdf_path = outdir / f"{stem}.pdf"
    svg_path = outdir / f"{stem}.svg"

    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")   # vector; dpi irrelevant for PDF
    fig.savefig(svg_path, bbox_inches="tight")
    print(f"  Saved: {png_path} (600 dpi)  {pdf_path} (PDF)  {svg_path} (SVG)")

    # --- The copy the manuscript includes ---
    # main.tex and supplementary.tex load figures from paper/ (graphicspath ./).
    # This function used to write only to figures/, so every rerun left the
    # paper, and the submission kit built from it, showing the June 2026
    # figures. Copy the PNG byte for byte, so the kit can check the two agree.
    if stem in SUBM_NAMES:
        shutil.copyfile(png_path, PAPER_DIR / f"{stem}.png")
        print(f"  Manuscript: {PAPER_DIR / (stem + '.png')}")

    # --- Submission copies ---
    subm_base = SUBM_NAMES.get(stem)
    if subm_base:
        SUBM_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(SUBM_DIR / f"{subm_base}.pdf", bbox_inches="tight")
        fig.savefig(SUBM_DIR / f"{subm_base}.png", dpi=600, bbox_inches="tight")
        fig.savefig(SUBM_DIR / f"{subm_base}.svg", bbox_inches="tight")
        print(f"  Submission: {SUBM_DIR}/{subm_base}.[pdf|png|svg]")

plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       10,
    "axes.labelsize":  10,
    "axes.titlesize":  11,
    "legend.fontsize": 9,
    "figure.dpi":      150,
})

COLORS = {
    "track_a": "#2166ac",
    "gross":   "#4d4d4d",
    "net":     "#1a9641",
    "neg":     "#d6604d",
}


# ─────────────────────────────────────────────────────────────────
# Figure 1: Track A cumulative P&L in sample, 2022-2024 and the 2025 window
# Source: is_pnl_track_a.parquet (run_ablation.py) and the run_holdout.py books
# ─────────────────────────────────────────────────────────────────

FIG1_WINDOWS = (
    # (title, P&L file, manifest prefix and suffix of its gross/net Sharpe keys, p-value key)
    ("In sample 2013–21 (weekly)", "is_pnl_track_a.parquet",
     ("backtest.track_a.is_gross_sharpe_weekly", "backtest.track_a.is_net_sharpe_weekly"), None),
    ("Exploratory 2022–24", "holdout_pnl_exploratory_2022_2024_track_a.parquet",
     ("window.exploratory_2022_2024.track_a.gross_sharpe",
      "window.exploratory_2022_2024.track_a.net_sharpe"),
     "window.exploratory_2022_2024.track_a.net_sharpe_nw_p"),
    ("Validation 2025 (re-used)", "holdout_pnl_track_a.parquet",
     ("window.locked_oos_2025.track_a.gross_sharpe",
      "window.locked_oos_2025.track_a.net_sharpe"),
     "window.locked_oos_2025.track_a.net_sharpe_nw_p"),
)


def fig_cumulative_pnl():
    """Cumulative gross and net P&L of the deployed Track A book in each window.

    The in-sample book is written by run_ablation.py (its baseline row, checked
    against the deployed figure); the two windows by run_holdout.py. Sharpe
    ratios and Newey-West p-values are read from the manifest.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6),
                             gridspec_kw={"width_ratios": [3, 1.4, 1]})
    for ax, (title, fname, (gross_key, net_key), p_key) in zip(axes, FIG1_WINDOWS):
        pnl = pd.read_parquet(PROC / fname)
        if "track" in pnl.columns:
            pnl = pnl.drop(columns="track")
        pnl.index = pd.to_datetime(pnl.index)
        ax.plot(pnl.index, pnl["gross_pnl"].cumsum() * 100, color=COLORS["gross"],
                alpha=0.7, lw=1.3, label="Gross")
        ax.plot(pnl.index, pnl["net_pnl"].cumsum() * 100, color=COLORS["net"],
                lw=1.8, label="Net of costs")
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        note = (f"Gross SR {float(_manifest_value(gross_key)):+.3f}\n"
                f"Net SR {float(_manifest_value(net_key)):+.3f}\n"
                f"{len(pnl)} days")
        if p_key:
            note += f", NW p={float(_manifest_value(p_key)):.2f}"
        ax.text(0.03, 0.04, note, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    axes[0].set_ylabel("Cumulative return (%, sum of daily P&L)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Track A: cumulative P&L of the deployed book", fontsize=11)
    plt.tight_layout()
    save_all_formats(fig, "fig1_cumulative_pnl")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Figure 2: Track A IS net Sharpe sensitivity heatmap
# Source: backtest_sensitivity.parquet (Track A only, spread_bps × impact_coeff)
#         Weekly base: spread=3 bps, impact=0.10 (boxed and labelled "base")
#         (backtest_sensitivity has no rebal_freq col; sensitivity_3d is used
#          when we need the weekly slice; here we show all spread×impact cells
#          at the IS daily-rebal estimate and annotate the weekly base cell.)
# ─────────────────────────────────────────────────────────────────

def fig_sensitivity_heatmap():
    # Use sensitivity_3d (has rebal_freq) — show weekly slice as main panel
    # plus daily and monthly as flanking panels.  All Track A only.
    sens = pd.read_parquet(PROC / "sensitivity_3d.parquet")
    sens_a = sens[sens.track == "track_a"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    rebal_labels = {1: "Daily (1d)", 5: "Weekly (5d)", 21: "Monthly (21d)"}

    for ax, rf in zip(axes, [1, 5, 21]):
        sub = sens_a[sens_a.rebal_freq == rf]
        pivot = sub.pivot(index="spread_bps", columns="impact_coeff",
                          values="net_pnl_sharpe")
        vabs = max(abs(float(pivot.values.min())),
                   abs(float(pivot.values.max())), 0.3)
        norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
        im = ax.imshow(pivot.values, cmap="RdYlGn", norm=norm, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns], fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{i}" for i in pivot.index], fontsize=8)
        ax.set_xlabel("Impact coeff η")
        ax.set_ylabel("Spread (bps)" if rf == 1 else "")
        ax.set_title(rebal_labels[rf])

        # Annotate cells
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = float(pivot.values[i, j])
                color = "white" if abs(val) > 0.4 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color, fontweight="bold")

        # Star the base cell (spread=3, impact=0.10) on the weekly panel
        if rf == 5:
            try:
                ri = list(pivot.index).index(3)
                ci = list(pivot.columns).index(0.10)
                ax.add_patch(plt.Rectangle(
                    (ci - 0.5, ri - 0.5), 1, 1,
                    fill=False, edgecolor="navy", lw=2.5))
                # Inside the box, under the cell's value: above it, the label
                # fell into the next row's cell. The caption gives the value.
                ax.text(ci, ri + 0.3, "base", ha="center", va="center",
                        fontsize=6.5, color="navy")
            except ValueError:
                pass

        fig.colorbar(im, ax=ax, label="Net Sharpe", shrink=0.8)

    fig.suptitle("Track A: IS Net Sharpe vs Cost Parameters & Rebalancing Frequency",
                 fontsize=11)
    plt.tight_layout()
    save_all_formats(fig, "fig2_sensitivity_heatmap")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Figure 3: Conformal coverage per fold — Track A (moved to Supplement)
# Source: conformal_coverage.parquet
# ─────────────────────────────────────────────────────────────────

def fig_conformal_coverage():
    cov = pd.read_parquet(PROC / "conformal_coverage.parquet")
    target = 0.90

    # Track A only (Track B has no deployable strategy; supplement shows Track A)
    sub = cov[cov.track == "track_a"].sort_values("fold")

    fig, ax = plt.subplots(figsize=(9, 5))
    folds = sub["fold"].astype(str)
    x = np.arange(len(folds))
    width = 0.27

    ax.bar(x - width, sub["coverage"].values * 100, width=width,
           color="#4393c3", alpha=0.8, label="Overall")
    ax.bar(x,          sub["coverage_calm"].values * 100, width=width,
           color="#92c5de", alpha=0.8, label="VIX≤20 (Calm)")
    ax.bar(x + width,  sub["coverage_stressed"].values * 100, width=width,
           color="#f4a582", alpha=0.8, label="VIX>20 (Stressed)")

    ax.axhline(target * 100, color="red", lw=1.5, ls="--",
               label=f"Target {target*100:.0f}%")
    ax.set_xticks(x)
    ax.set_xticklabels(folds, rotation=45, ha="right")
    ax.set_xlabel("Walk-forward Fold (Test Year)")
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Track A: Conformal Prediction Coverage (90% Target) by VIX Regime")
    ax.set_ylim(30, 102)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    mean_cov = sub["coverage"].mean()
    ax.text(0.98, 0.98, f"Mean: {mean_cov*100:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))

    plt.tight_layout()
    save_all_formats(fig, "fig3_conformal_coverage")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Figure 4: Multi-window Track A net Sharpe, the centerpiece figure.
#
# The values are READ from results/manifest/manifest.json at render time. They
# used to be a hard-coded list with a comment saying "numbers from manifest
# (not fabricated)", which was true when written and silently false afterwards:
# the constants stayed pinned to the Array-era spec hash while the pipeline was
# re-run, so the figure would have contradicted the tables in its own paper.
# A missing key now raises instead of falling back to a stale constant.
# ─────────────────────────────────────────────────────────────────

def _manifest_value(key: str):
    """Read one manifest scalar, raising if it is absent.

    Silence here is the failure mode that matters: a figure that quietly keeps
    a previous run's number is worse than one that does not render.
    """
    import json

    path = ROOT / "results" / "manifest" / "manifest.json"
    entry = json.loads(path.read_text()).get(key)
    if entry is None:
        raise KeyError(
            f"manifest key {key!r} is missing from {path}; rerun the stage that "
            "records it rather than hard-coding the value here"
        )
    return entry.get("value") if isinstance(entry, dict) else entry


def fig_is_oos_comparison():
    is_sr = float(_manifest_value("synthesis.track_a.is_net_sharpe_weekly"))
    expl_sr = float(_manifest_value("synthesis.track_a.exploratory_2022_2024_net_sharpe"))
    oos_sr = float(_manifest_value("oos.track_a.net_sharpe"))
    oos_t = float(_manifest_value("oos.track_a.net_sharpe_tstat"))
    oos_p = float(_manifest_value("oos.track_a.net_sharpe_pvalue"))
    oos_n = int(_manifest_value("oos.track_a.n_days"))

    windows = [
        "IS 2013–21\n(weekly)",
        "Exploratory\n2022–24",
        "Validation 2025\n(Jan–Jul)",
    ]
    net_sharpes = [is_sr, expl_sr, oos_sr]
    verdict = "n.s., " if oos_p >= 0.05 else ""
    p_annot = [None, None, f"t={oos_t:.2f}, p={oos_p:.2f}\n({verdict}n={oos_n}d)"]

    bar_colors = [
        COLORS["track_a"] if v >= 0 else COLORS["neg"]
        for v in net_sharpes
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(windows, net_sharpes, color=bar_colors,
                  edgecolor="black", linewidth=0.8, width=0.5)
    ax.axhline(0, color="black", lw=1.0)
    ax.set_ylabel("Track A Net Sharpe Ratio")
    ax.set_title("CAVAL Track A: Net Sharpe Across Evaluation Windows\n"
                 f"(IS weekly rebal, {is_sr:+.3f}; exploratory 2022–24 {expl_sr:+.2f}; "
                 f"validation 2025 {oos_sr:+.2f})")
    ax.set_ylim(min(net_sharpes) - 0.25, max(net_sharpes) + 0.45)
    ax.grid(True, alpha=0.3, axis="y")

    for bar, val, ann in zip(bars, net_sharpes, p_annot):
        offset = 0.03 if val >= 0 else -0.06
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:+.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
        if ann:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    val + 0.14,
                    ann,
                    ha="center", va="bottom", fontsize=8, color="darkred",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="mistyrose",
                              alpha=0.85))

    # DSR range over the trial counts of tab:dsr, and the Track B discovery count
    import json
    entries = json.loads((ROOT / "results" / "manifest" / "manifest.json").read_text())
    dsr = [float(e["value"] if isinstance(e, dict) else e) for k, e in entries.items()
           if k.startswith("dsr_table.track_a.n") and k.endswith(".dsr")]
    if not dsr:
        raise KeyError("no dsr_table.track_a.n*.dsr keys in the manifest; run src/fdr/run_dsr.py")
    n_b = int(_manifest_value("fdr.track_b.n_selected_bh"))
    ax.text(0.02, 0.97,
            f"DSR (IS): {min(dsr):.2f} to {max(dsr):.2f} (threshold 0.95)\n"
            f"Track B: {n_b} BH feature{'s' if n_b != 1 else ''} of 30",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))

    plt.tight_layout()
    save_all_formats(fig, "fig4_is_oos_comparison")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Figure 5: Track A signal IC decay by holding period
# Primary source: ic_by_fold.parquet (ensemble IC per year, Track A)
#   — shows the per-fold IC stability, not a horizon curve.
# We compute a horizon curve from OHLCV if available; if that's slow/missing
# we fall back to a fold-level bar chart of ensemble IC (legitimate Track A data).
# ─────────────────────────────────────────────────────────────────

def fig_signal_decay():
    ic = pd.read_parquet(PROC / "ic_by_fold.parquet")
    ta = ic[ic.track == "track_a"].copy()
    ta["fold"] = ta["fold"].astype(str)

    # ── Horizon curve: rank IC of the deployed composite at each horizon ──
    # The IC on date t is the cross-sectional Spearman correlation, over the
    # Screen 0 eligible names, between the composite signal and the compounded
    # return from close t to close t+h; the simulator credits a signal formed at
    # close t with the return from t to t+1, so h=1 is the first day it earns.
    # Returns are the clipped in-sample panel every book is scored on. Every
    # weekly date of 2013-2021 enters. (An earlier version averaged only the
    # first 50 weekly dates, i.e. 2013, on unclipped prices.)
    horizons = [1, 5, 10, 15, 21]
    horizon_results = {}
    horizon_computed = False
    ohlcv_path = PROC / "daily_ohlcv_v3.parquet"
    sig_paths = {t: PROC / f"signals_{t}.parquet" for t in ("track_a", "track_b")}
    if ohlcv_path.exists() and sig_paths["track_a"].exists():
        from src.backtest import books
        sigs = {t: pd.read_parquet(p_) for t, p_ in sig_paths.items() if p_.exists()}
        elig = pd.read_parquet(PROC / "features_all.parquet", columns=["s0_eligible"])
        elig = elig["s0_eligible"].astype(bool).unstack("ticker")
        elig.index = pd.to_datetime(elig.index)
        tickers = sorted(set().union(*(set(s_.columns) for s_ in sigs.values())))
        ret, _, _ = books.load_market_panel(pd.read_parquet(ohlcv_path), tickers,
                                            "2013-01-01", "2021-12-31")
        logr = np.log1p(ret.clip(lower=-0.99))
        cum, valid = logr.fillna(0.0).cumsum(), logr.notna().astype(int).cumsum()
        for track, sig in sigs.items():
            sig = sig.copy()
            sig.index = pd.to_datetime(sig.index)
            dates = sig.index.intersection(ret.index)[::5]
            horizon_results[track] = {}
            for h in horizons:
                fwd = np.expm1(cum.shift(-h) - cum).where(valid.shift(-h) - valid == h)
                ics = []
                for d in dates:
                    if d not in fwd.index or pd.isna(fwd.loc[d]).all():
                        continue
                    ok = elig.loc[d].reindex(sig.columns).fillna(False) if d in elig.index \
                        else pd.Series(False, index=sig.columns)
                    pair = pd.concat([sig.loc[d][ok[ok].index],
                                      fwd.loc[d].reindex(ok[ok].index)], axis=1).dropna()
                    if len(pair) > 50:
                        ics.append(pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank()))
                horizon_results[track][h] = float(np.nanmean(ics)) if ics else np.nan
            print(f"  IC by horizon, {track}: "
                  + ", ".join(f"{h}d {horizon_results[track][h]:+.4f}" for h in horizons))
        horizon_computed = True

    if horizon_computed:
        # ── Panel A: horizon decay; Panel B: per-fold ensemble IC ──────
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ax = axes[0]
        styles = {"track_a": (COLORS["track_a"], "o-", "Track A"),
                  "track_b": ("#b2182b", "s--", "Track B")}
        for track, res in horizon_results.items():
            color, marker, label = styles[track]
            ax.plot(horizons, [res.get(h, np.nan) for h in horizons], marker,
                    color=color, lw=2, ms=6, label=label)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.axvline(5, color="gray", lw=1.2, ls=":", alpha=0.7)
        ax.text(5.3, 0.98, "Weekly rebal.", fontsize=8, color="gray",
                transform=ax.get_xaxis_transform(), va="top")
        ax.set_xlabel("Horizon $h$ (trading days)")
        ax.set_ylabel("Mean rank IC, signal vs. $h$-day return")
        ax.set_title("IC of the composite by horizon (IS 2013–21)")
        ax.set_xticks(horizons)
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        colors_fold = [COLORS["track_a"]] * len(ta)
        ax2.bar(ta["fold"], ta["ensemble"], color=colors_fold,
                edgecolor="black", linewidth=0.5, alpha=0.85)
        ax2.axhline(ta["ensemble"].mean(), color="navy", lw=1.5, ls="--",
                    label=f"Mean IC = {ta['ensemble'].mean():.3f}")
        ax2.set_xlabel("Walk-forward Fold (Year)")
        ax2.set_ylabel("Ensemble IC (Spearman)")
        ax2.set_title("Track A: Per-Fold Ensemble IC (IS 2013–21)")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3, axis="y")
        ax2.set_xticklabels(ta["fold"], rotation=45, ha="right")

        fig.suptitle("Signal quality: IC by horizon and walk-forward stability",
                     fontsize=11)
    else:
        # ── Fallback: fold-level bar chart only ─────────────────────────
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(ta["fold"], ta["ensemble"], color=COLORS["track_a"],
               edgecolor="black", linewidth=0.5, alpha=0.85)
        ax.axhline(ta["ensemble"].mean(), color="navy", lw=1.5, ls="--",
                   label=f"Mean IC = {ta['ensemble'].mean():.3f}")
        ax.set_xlabel("Walk-forward Fold (Year)")
        ax.set_ylabel("Ensemble IC (Spearman)")
        ax.set_title("Track A: Per-Fold Ensemble IC (IS 2013–21, Walk-forward)\n"
                     "[Horizon decay: signals_track_a.parquet not found; showing fold IC]")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_xticklabels(ta["fold"], rotation=45, ha="right")


    plt.tight_layout()
    save_all_formats(fig, "fig5_signal_decay")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Figure 6: Track A SHAP feature importance
# Source: shap_summary.parquet (Track A only)
#         fdr_results.parquet  (bh_rejected column marks significant features)
# BH-significant features highlighted in green; others gray.
# ─────────────────────────────────────────────────────────────────

def fig_shap_importance():
    shap = pd.read_parquet(PROC / "shap_summary.parquet")
    fdr  = pd.read_parquet(PROC / "fdr_results.parquet")

    # Track A only
    shap_a = shap[shap.track == "track_a"]
    fdr_a  = fdr[fdr.track == "track_a"]

    # Mean |SHAP| across models, every feature (a top-15 cut hid three of the
    # seven BH-selected features)
    importance = (shap_a.groupby("feature")["mean_abs_shap"]
                        .mean()
                        .sort_values(ascending=False))

    # BH-significant features
    rej = set(fdr_a.loc[fdr_a["bh_rejected"], "feature"].tolist())

    colors = ["#1a9641" if f in rej else "#cccccc" for f in importance.index]

    fig, ax = plt.subplots(figsize=(8, 8.5))
    ax.barh(range(len(importance)), importance.values, color=colors, edgecolor="none")
    ax.set_yticks(range(len(importance)))
    ax.set_yticklabels(importance.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| (XGB + LGBM average)")
    ax.set_title("Track A: SHAP Feature Importance\n"
                 f"BH-Significant Features (q=0.10, {len(rej)} of {len(importance)}) Highlighted")
    ax.grid(True, alpha=0.3, axis="x")

    legend_els = [
        Patch(facecolor="#1a9641", label=f"BH-significant (q=0.10, n={len(rej)})"),
        Patch(facecolor="#cccccc", label="Not significant"),
    ]
    ax.legend(handles=legend_els, loc="lower right", fontsize=9)

    plt.tight_layout()
    save_all_formats(fig, "fig6_shap_importance")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Figure 7: Regime-signal net SR bar chart
# Source: regime_signal_results.parquet (pre-computed by run_regime_signal.py)
# Reproduces the plot_results() logic from run_regime_signal.py without
# re-running the heavy signal-construction pipeline.
# ─────────────────────────────────────────────────────────────────

def fig_regime_signal():
    res_path = PROC / "regime_signal_results.parquet"
    if not res_path.exists():
        print(f"  SKIP fig7: {res_path} not found — run src/backtest/run_regime_signal.py first")
        return

    df = pd.read_parquet(res_path)

    VARIANTS = ["static", "regime_adaptive", "calm_only", "stressed_only"]
    years = ["2022", "2023", "2024", "OOS (2022-24)"]
    x = np.arange(len(years))
    width = 0.18

    colors = {
        "static":           "#1f77b4",
        "regime_adaptive":  "#ff7f0e",
        "calm_only":        "#2ca02c",
        "stressed_only":    "#d62728",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax_i, track in enumerate(["track_a", "track_b"]):
        ax = axes[ax_i]
        sub = df[df["track"] == track]
        for v_i, variant in enumerate(VARIANTS):
            vs = sub[sub["variant"] == variant]
            vals = []
            for yr in years:
                row = vs[vs["period"] == yr]
                vals.append(float(row["net_sr"].iloc[0]) if len(row) > 0 else np.nan)
            offset = (v_i - 1.5) * width
            ax.bar(x + offset, vals, width, label=variant,
                   color=colors[variant], alpha=0.85)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{track.upper()}: Regime Signal Variants", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(years, fontsize=9)
        ax.set_ylabel("Net Sharpe Ratio")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_all_formats(fig, "fig7_regime_signal")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    print("=== Regenerating Paper Figures (REBUILT pipeline, Track A) ===\n")

    print("Figure 1: Track A cumulative P&L (in sample, exploratory, validation) ...")
    fig_cumulative_pnl()

    print("Figure 2: Track A cost sensitivity heatmap (IS, spread×impact) ...")
    fig_sensitivity_heatmap()

    print("Figure 3: Track A conformal coverage (supplement) ...")
    fig_conformal_coverage()

    print("Figure 4: Multi-window net Sharpe bar chart (IS/exploratory/validation) ...")
    fig_is_oos_comparison()

    print("Figure 5: Track A signal IC decay / fold stability ...")
    fig_signal_decay()

    print("Figure 6: Track A SHAP importance ...")
    fig_shap_importance()

    print("Figure 7: Regime-signal net SR bar chart ...")
    fig_regime_signal()

    print(f"\nAll figures saved to: {FIG_DIR}/")
    figs = sorted(FIG_DIR.glob("fig[1-7]*.png"))
    for f in figs:
        print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")

    print(f"\nSubmission copies in: {SUBM_DIR}/")
    subm_figs = sorted(SUBM_DIR.glob("Fig*.pdf"))
    for f in subm_figs:
        print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
