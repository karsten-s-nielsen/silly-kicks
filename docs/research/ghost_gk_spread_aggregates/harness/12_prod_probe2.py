"""Stage-B probe 2: training-row collisions of cached queries, KDE block cost, and end-to-end predict_density.

An ADR-128 pipeline since refit 4.144.0 (owner ruling 25): it reads the artifact from the private dataset
``ghost_gk_full`` (`_probes`), no longer from a DGX home folder; the printed lines are unchanged.
"""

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
    GhostGkModel,
    _kde_density_vectorized,
    _leaf_match_weights,
    _vectorized_leaf_indices,
)


def peak_gb():
    import resource  # POSIX only (the job runs on Linux): imported here so the module imports on any platform

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run(art: pathlib.Path) -> None:
    m = GhostGkModel.load(art)
    tl = m._training_leaves
    if tl is None or m._training_gk_x is None or m._training_gk_y is None:
        raise RuntimeError("a full artifact carries its training arrays")
    feat_all = pd.read_parquet(art / "_feature_cache/features.parquet")
    feat = feat_all.iloc[:8][GHOST_GK_FEATURE_NAMES]
    xq = feat.values.astype(np.float64)
    ql = _vectorized_leaf_indices(m._tree_nodes, xq)
    print("peak GB after load+cache", round(peak_gb(), 2), flush=True)

    # --- collision check: are cache rows SEEN by the model? ---
    hits = 0
    for i in range(8):
        eq = (tl == ql[i][None, :]).all(axis=1)
        hits += int(eq.any())
    print(f"COLLISION: {hits}/8 query leaf-vectors exactly match a training row", flush=True)
    print("peak GB after collision", round(peak_gb(), 2), flush=True)

    gxx, gyy = np.meshgrid(_GRID_X, _GRID_Y, indexing="ij")
    gp = np.vstack([gxx.ravel(), gyy.ravel()])
    w = _leaf_match_weights(tl, ql[:4], query_block=1)
    for tb in (1024, 65536):
        t0 = time.time()
        _kde_density_vectorized(m._training_gk_x, m._training_gk_y, w[0], gp, train_block=tb)
        print(f"KDE k=1039502 train_block={tb}: {time.time() - t0:.2f}s  peak GB {peak_gb():.2f}", flush=True)
    del w

    # --- true end-to-end predict_density, batches of 4 ---
    d = None
    for rep in range(2):
        t0 = time.time()
        d = m.predict_density(feat.iloc[:4], kde_backend="vectorized")
        dt = time.time() - t0
        print(
            f"predict_density batch=4 rep{rep}: {dt:.2f}s total = {dt / 4:.2f}s/query  peak GB {peak_gb():.2f}",
            flush=True,
        )
    if d is None:
        raise RuntimeError("predict_density ran no repetition")
    print("spread[0]", d[0].spread, "mean", d[0].mean_x, d[0].mean_y, flush=True)


PIPELINE = probe_pipeline("12_prod_probe2", "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe2", run)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
