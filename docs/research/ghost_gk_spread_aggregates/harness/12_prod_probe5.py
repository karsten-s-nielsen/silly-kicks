"""Stage-B probe 5: the equality-block memory of the STOCK `_leaf_match_weights` signature (query_block=64).

An ADR-128 pipeline since refit 4.144.0 (owner ruling 25): it reads the artifact from the private dataset
``ghost_gk_full`` (`_probes`), no longer from a DGX home folder; the printed lines are unchanged.
"""

import pathlib
import time

import pandas as pd

from docs.research.ghost_gk_spread_aggregates.harness._probes import probe_pipeline
from scripts._stages import main
from silly_kicks.tracking._ghost_gk import (
    GHOST_GK_FEATURE_NAMES,
    GhostGkModel,
    _leaf_match_weights,
    _vectorized_leaf_indices,
)


def peak():
    import resource  # POSIX only (the job runs on Linux): imported here so the module imports on any platform

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run(art: pathlib.Path) -> None:
    m = GhostGkModel.load(art)
    tl = m._training_leaves
    if tl is None:
        raise RuntimeError("a full artifact carries its training leaves")
    n_train, n_trees = tl.shape
    print(f"eq block bytes at stock query_block=64: {64 * n_train * n_trees / 1e9:.1f} GB", flush=True)
    feat = pd.read_parquet(art / "_feature_cache/features.parquet").iloc[:64][GHOST_GK_FEATURE_NAMES]
    ql = _vectorized_leaf_indices(m._tree_nodes, feat.values.astype("float64"))
    print("peak GB before", round(peak(), 2), flush=True)
    t0 = time.time()
    w = _leaf_match_weights(tl, ql)  # STOCK signature, default query_block=64
    dt = time.time() - t0
    print(
        f"STOCK _leaf_match_weights 64 queries: {dt:.1f}s  peak GB {peak():.2f}  W {w.nbytes / 1e9:.2f}GB", flush=True
    )


PIPELINE = probe_pipeline("12_prod_probe5", "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe5", run)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
