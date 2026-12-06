"""Stage-B probe 3: the 36k hardware control and the leave-self-out spreads of SEEN queries.

An ADR-128 pipeline since refit 4.144.0 (owner ruling 25): it reads the full artifact from the private dataset
``ghost_gk_full`` (`_probes`), no longer from a DGX home folder. Section A's control was the July 36k artifact with
its training arrays in a DGX checkout; the dataset holds no such control (the bundled artifacts are parameters-only
since spec 2026-07-20), so the probe says so, as the DGX run said when the folder was absent. Section B's lines are
unchanged.
"""

import pathlib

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


def peak_gb():
    import resource  # POSIX only (the job runs on Linux): imported here so the module imports on any platform

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def spread_from(probs):
    p = probs / probs.sum()
    nz = p[p > 0]
    return float(np.exp(float(-np.sum(nz * np.log(nz)))) * GRID_RESOLUTION**2)


def run(art: pathlib.Path) -> None:
    # ---- A. the 36k hardware control: not in the dataset (the DGX run printed the same when it was absent) ----
    print("[A] 36k artifact not present in the dataset (the bundled artifacts are parameters-only)", flush=True)

    # ---- B. Stage-B: leave-self-out control for SEEN queries ----
    m = GhostGkModel.load(art)
    tl, gx, gy = m._training_leaves, m._training_gk_x, m._training_gk_y
    if tl is None or gx is None or gy is None:
        raise RuntimeError("a full artifact carries its training arrays")
    feat = pd.read_parquet(art / "_feature_cache/features.parquet")[GHOST_GK_FEATURE_NAMES]
    gxx, gyy = np.meshgrid(_GRID_X, _GRID_Y, indexing="ij")
    gp = np.vstack([gxx.ravel(), gyy.ravel()])

    rng = np.random.default_rng(7)
    idx = rng.choice(len(feat), 3, replace=False)
    ql = _vectorized_leaf_indices(m._tree_nodes, feat.iloc[idx].values.astype(np.float64))
    for j, i in enumerate(idx):
        w = _leaf_match_weights(tl, ql[j : j + 1], query_block=1)[0]
        s_seen = spread_from(_kde_density_vectorized(gx, gy, w, gp, train_block=1024))
        # exclude every exact leaf-vector twin of this query
        twin = (tl == ql[j][None, :]).all(axis=1)
        keep = ~twin
        s_lso = spread_from(_kde_density_vectorized(gx[keep], gy[keep], w[keep], gp, train_block=1024))
        print(
            f"[B] row {i}: n_twins={int(twin.sum())} spread_seen={s_seen:.6f} spread_leave_self_out={s_lso:.6f} "
            f"rel_delta={abs(s_seen - s_lso) / s_seen:.3e}",
            flush=True,
        )
        del w
    print("[B] peak GB", round(peak_gb(), 2), flush=True)


PIPELINE = probe_pipeline("12_prod_probe3", "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe3", run)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
