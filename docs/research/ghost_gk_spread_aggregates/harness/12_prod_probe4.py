"""Stage-B probe 4: the throughput and worker memory of a forked process pool over the density path.

An ADR-128 pipeline since refit 4.144.0 (owner ruling 25): it reads the artifact from the private dataset
``ghost_gk_full`` (`_probes`), no longer from a DGX home folder; the printed lines are unchanged. The pool is what
the probe measures (4, 8 and 16 forked workers), so it stays inside its one unit; the workers inherit the loaded
model through fork (the module-level ``G``), as on the DGX.
"""

import multiprocessing as mp
import pathlib
import time

import numpy as np
import pandas as pd

from docs.research.ghost_gk_spread_aggregates.harness._probes import probe_pipeline
from scripts._stages import main
from silly_kicks.tracking._ghost_gk import (
    _GRID_X,
    _GRID_Y,
    GHOST_GK_FEATURE_NAMES,
    GRID_RESOLUTION,
    GhostGkModel,
    _kde_density_vectorized,
    _leaf_match_weights,
    _vectorized_leaf_indices,
)

G: dict = {}


def init(art: pathlib.Path) -> None:
    m = GhostGkModel.load(art)
    gxx, gyy = np.meshgrid(_GRID_X, _GRID_Y, indexing="ij")
    G["tl"], G["gx"], G["gy"] = m._training_leaves, m._training_gk_x, m._training_gk_y
    G["gp"] = np.vstack([gxx.ravel(), gyy.ravel()])
    G["gxx"], G["gyy"] = gxx, gyy


def work(qleaf):
    import resource  # POSIX only (the job runs on Linux): imported here so the module imports on any platform

    w = _leaf_match_weights(G["tl"], qleaf[None, :], query_block=1)[0]
    p = _kde_density_vectorized(G["gx"], G["gy"], w, G["gp"], train_block=1024)
    p = p / p.sum()
    nz = p[p > 0]
    spread = float(np.exp(float(-np.sum(nz * np.log(nz)))) * GRID_RESOLUTION**2)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    return spread, float(np.sum(p * G["gxx"])), float(np.sum(p * G["gyy"])), rss


def run(art: pathlib.Path) -> None:
    import resource  # POSIX only (the job runs on Linux): imported here so the module imports on any platform

    ctx = mp.get_context("fork")  # the DGX run's start method, without setting the process-wide default
    init(art)
    feat = pd.read_parquet(art / "_feature_cache/features.parquet")[GHOST_GK_FEATURE_NAMES]
    rng = np.random.default_rng(11)
    idx = rng.choice(len(feat), 16, replace=False)
    ql = _vectorized_leaf_indices(GhostGkModel.load(art)._tree_nodes, feat.iloc[idx].values.astype(np.float64))
    parent_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"parent peak GB after load {parent_gb:.2f}", flush=True)
    res = []
    for nw in (4, 8, 16):
        t0 = time.time()
        with ctx.Pool(nw) as pool:
            res = pool.map(work, list(ql), chunksize=1)
        dt = time.time() - t0
        wmax = max(r[3] for r in res)
        print(
            f"[P] workers={nw}: 16 queries in {dt:.1f}s -> {dt / 16:.2f}s/query wall, "
            f"throughput {16 / dt * 3600:.0f} q/hour, worker peak RSS {wmax:.2f} GB",
            flush=True,
        )
    print("[P] sample spreads", [round(r[0], 3) for r in res[:5]], flush=True)


PIPELINE = probe_pipeline("12_prod_probe4", "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe4", run)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
