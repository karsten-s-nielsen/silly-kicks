"""Stage-B probe 1: leaf-match weight cost and memory of the full ghost-GK artifact, per query block.

An ADR-128 pipeline since refit 4.144.0 (owner ruling 25): it reads the artifact from the private dataset
``ghost_gk_full`` (`_probes`), no longer from a DGX home folder; the printed lines are unchanged.
"""

import pathlib
import time

import numpy as np
import pandas as pd

from docs.research.ghost_gk_spread_aggregates.harness._probes import probe_pipeline
from scripts._stages import main


def run(art: pathlib.Path) -> None:
    t0 = time.time()
    from silly_kicks.tracking._ghost_gk import (
        GHOST_GK_FEATURE_NAMES,
        GhostGkModel,
        _leaf_match_weights,
        _vectorized_leaf_indices,
    )

    print("import s", round(time.time() - t0, 2), flush=True)

    t0 = time.time()
    m = GhostGkModel.load(art)
    print("load s", round(time.time() - t0, 2), flush=True)
    tl = m._training_leaves
    if tl is None:
        raise RuntimeError("a full artifact carries its training leaves")
    print("training_leaves", tl.shape, tl.dtype, "bytes GB", round(tl.nbytes / 1e9, 2), flush=True)

    feat = pd.read_parquet(art / "_feature_cache/features.parquet").iloc[:8][GHOST_GK_FEATURE_NAMES]
    xq = feat.values.astype(np.float64)
    t0 = time.time()
    ql = _vectorized_leaf_indices(m._tree_nodes, xq)
    print("leaf traversal 8q s", round(time.time() - t0, 3), flush=True)

    for qb in (1, 2, 4):
        t0 = time.time()
        w = _leaf_match_weights(tl, ql[:qb], query_block=qb)
        dt = time.time() - t0
        print(
            f"leaf_match_weights q={qb}: {dt:.2f}s  ({dt / qb:.2f}s/query)  W {w.shape} {w.nbytes / 1e9:.2f}GB",
            flush=True,
        )
        nz = (w[0] > 0).sum()
        print("   nonzero rows q0:", nz, "frac", round(nz / tl.shape[0], 4), flush=True)
        del w


PIPELINE = probe_pipeline("12_prod_probe1", "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe1", run)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
