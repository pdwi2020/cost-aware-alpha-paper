"""Monte Carlo stability of the BH/BHY selections (referee point R1-4b).

The FDR stage reports one seeded run of the stationary bootstrap (seed 42,
B = N_BOOTSTRAP). A feature whose p-value lies near a BH or BHY cutoff can be
admitted under one bootstrap seed and not under another, so a single count can
change between runs that differ only in the random draws. This stage re-runs
the bootstrap of the main FDR stage under ``N_SEEDS`` consecutive seeds (the
reported seed first) on the same daily IC series, family and q, and records:

    fdr.<track>.seed_stability.n_seeds
    fdr.<track>.seed_stability.{bh,bhy}_count_{min,max,mode,reported}
    fdr.<track>.seed_stability.{bh,bhy}_count_share_reported   share of seeds
        that reproduce the reported count
    fdr.<track>.seed_stability.<feature>.{bh,bhy}_share         for every feature
        admitted under at least one seed
    fdr.<track>.seed_stability.<feature>.p_mc_se                Monte Carlo SE of
        the reported p, sqrt(p(1-p)/B)

Outputs
-------
    data/processed/fdr_seed_stability.parquet   one row per (track, seed, feature)
    results/staging/fdr_seed_stability.json

Run
---
    python3 -u src/fdr/record_fdr_seed_stability.py        (about 20 minutes)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import src.manifest as manifest  # noqa: E402
from src.data.lean_load import load_features_lean  # noqa: E402
from src.fdr import daily_ic  # noqa: E402
from src.fdr.bh_correction import benjamini_hochberg, bhy_procedure  # noqa: E402
from src.fdr.run_fdr import (  # noqa: E402
    BLOCK_LENGTH_DAYS,
    BOOTSTRAP_SEED,
    FDR_Q,
    N_BOOTSTRAP,
    stationary_bootstrap_pvalue,
)
from src.features.feature_spec import feature_columns  # noqa: E402

N_SEEDS = 20
TRACKS = (("track_a", "target_track_a"), ("track_b", "target_track_b"))
OUT_PARQUET = ROOT / "data" / "processed" / "fdr_seed_stability.parquet"
OUT_JSON = ROOT / "results" / "staging" / "fdr_seed_stability.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def selections(p: pd.Series, q: float = FDR_Q) -> tuple[pd.Series, pd.Series]:
    """BH and BHY rejections over the full family (an undefined p counts as 1)."""
    vals = p.fillna(1.0).to_numpy(dtype=float)
    bh, _ = benjamini_hochberg(vals, q=q)
    bhy, _ = bhy_procedure(vals, q=q)
    return pd.Series(bh, index=p.index), pd.Series(bhy, index=p.index)


def summarise(rows: pd.DataFrame, reported_seed: int, n_boot: int) -> dict:
    """Count distribution and per-feature admission shares for one track."""
    per_seed = rows.groupby("seed")[["bh", "bhy"]].sum().astype(int)
    out = {"n_seeds": int(len(per_seed))}
    for rule in ("bh", "bhy"):
        counts = per_seed[rule]
        reported = int(counts.loc[reported_seed])
        out[f"{rule}_count_min"] = int(counts.min())
        out[f"{rule}_count_max"] = int(counts.max())
        out[f"{rule}_count_mode"] = int(counts.mode().min())
        out[f"{rule}_count_reported"] = reported
        out[f"{rule}_count_share_reported"] = float((counts == reported).mean())
    shares = rows.groupby("feature")[["bh", "bhy"]].mean()
    ref = rows.loc[rows["seed"] == reported_seed].set_index("feature")["p"]
    features = {}
    for f, r in shares.loc[(shares["bh"] > 0) | (shares["bhy"] > 0)].iterrows():
        p = float(ref.loc[f])
        features[f] = {"bh_share": float(r["bh"]), "bhy_share": float(r["bhy"]),
                       "p_reported": p, "p_mc_se": float(np.sqrt(p * (1 - p) / n_boot))}
    out["features"] = features
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    seeds = [BOOTSTRAP_SEED + k for k in range(args.n_seeds)]

    df_cache: dict[str, pd.DataFrame] = {}

    def panel() -> pd.DataFrame:
        if "df" not in df_cache:
            df = load_features_lean(daily_ic.FEATURES_PATH)
            df.index = df.index.set_levels(
                [df.index.levels[0], pd.to_datetime(df.index.levels[1])])
            df_cache["df"] = df
        return df_cache["df"]

    import pyarrow.parquet as pq
    features = feature_columns(pd.DataFrame(columns=pq.read_schema(
        str(daily_ic.FEATURES_PATH)).names))

    all_rows, payload = [], {"B": N_BOOTSTRAP, "q": FDR_Q, "seeds": seeds, "tracks": {}}
    for track, target in TRACKS:
        ic = daily_ic.load_or_compute(track, panel, features, target)
        log(f"=== {track}: {len(features)} features, {len(ic)} days, "
            f"{len(seeds)} seeds x B={N_BOOTSTRAP}")
        rows = []
        for s in seeds:
            p = pd.Series({f: stationary_bootstrap_pvalue(
                ic[f], block_len=BLOCK_LENGTH_DAYS, n=N_BOOTSTRAP, seed=s)["boot_p"]
                for f in features})
            bh, bhy = selections(p)
            rows.append(pd.DataFrame({"track": track, "seed": s, "feature": p.index,
                                      "p": p.to_numpy(), "bh": bh.to_numpy(),
                                      "bhy": bhy.to_numpy()}))
            log(f"  seed {s}: BH {int(bh.sum())}  BHY {int(bhy.sum())}  "
                f"({time.time() - t0:.0f}s)")
        tr = pd.concat(rows, ignore_index=True)
        all_rows.append(tr)
        payload["tracks"][track] = summarise(tr, BOOTSTRAP_SEED, N_BOOTSTRAP)

    pd.concat(all_rows, ignore_index=True).to_parquet(OUT_PARQUET, index=False)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    if not args.no_manifest:
        for track, summ in payload["tracks"].items():
            ns = f"fdr.{track}.seed_stability"
            meta = {"B": N_BOOTSTRAP, "q": FDR_Q, "seeds": f"{seeds[0]}..{seeds[-1]}",
                    "source": "src/fdr/record_fdr_seed_stability.py"}
            t = "A" if track == "track_a" else "B"
            for k, v in summ.items():
                if k != "features":
                    manifest.record(f"{ns}.{k}", v, stage="fdr", track=t, meta=meta)
            for f, d in summ["features"].items():
                for k, v in d.items():
                    manifest.record(f"{ns}.{f}.{k}", v, stage="fdr", track=t)
    for track, summ in payload["tracks"].items():
        log(f"{track}: BH {summ['bh_count_min']}-{summ['bh_count_max']} "
            f"(reported {summ['bh_count_reported']}, in {summ['bh_count_share_reported']:.0%} of seeds)  "
            f"BHY {summ['bhy_count_min']}-{summ['bhy_count_max']} "
            f"(reported {summ['bhy_count_reported']}, in {summ['bhy_count_share_reported']:.0%} of seeds)")
    log(f"Total elapsed: {time.time() - t0:.0f}s")
    return payload


if __name__ == "__main__":
    main()
