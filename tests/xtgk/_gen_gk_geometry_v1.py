"""Generate ``tests/xtgk/data/gk_geometry_v1.json``: v1's GK-distribution geometry on the fixture matches (refit
4.144.0; spec docs/superpowers/specs/2026-11-23-gk-distribution-geometry-design.md section 4).

v1 is commit 2e9e646f (``5c544305^``, before ADR-121 deleted ``resolve_gk_geometry`` and ``compute_xt_gk``). Its
composition is RUN, in a process of its own against a checkout of that commit outside the working tree
(`scripts._old_checkout`): the provider rule ``_resolve_single_provider`` + ``native_origin_is_trusted``, the scope
``_gk_distribution_mask``, one ``link_actions_to_frames``, then ``resolve_gk_geometry`` -- the lines of
``compute_xt_gk`` that filled the six columns (``silly_kicks/tracking/_xt_gk.py:437-470`` at that commit). The output
is deterministic, so a rerun writes the same bytes.

    python -m tests.xtgk._gen_gk_geometry_v1
"""

from __future__ import annotations

import json
import math
import pathlib
import tempfile

import pandas as pd

V1_COMMIT = "2e9e646f539b41074d9eb1e9eb7734258d92dc49"
OUT = pathlib.Path(__file__).parent / "data" / "gk_geometry_v1.json"
COLUMNS = (
    "is_gk_distribution",
    "xt_gk_origin_x",
    "xt_gk_origin_y",
    "xt_gk_origin_source",
    "xt_gk_dest_x",
    "xt_gk_dest_y",
    "xt_gk_dest_source",
)

#: v1's composition, run in the old checkout (it refuses a module that resolves outside the checkout).
_V1_PROGRAM = r"""
import json, os, sys
import numpy as np
import pandas as pd
from silly_kicks.tracking import link_actions_to_frames
from silly_kicks.tracking._gk_geometry import native_origin_is_trusted, resolve_gk_geometry
from silly_kicks.tracking import _xt_gk
spec = json.loads(sys.argv[1])
root = os.path.realpath(spec["checkout"])
if os.path.commonpath([root, os.path.realpath(_xt_gk.__file__)]) != root:
    raise SystemExit(f"v1 imported {_xt_gk.__file__}, not the checkout {root}")
actions = pd.read_parquet(spec["actions"])
frames = pd.read_parquet(spec["frames"])
distrust = not native_origin_is_trusted(_xt_gk._resolve_single_provider(frames))
in_scope = np.asarray(_xt_gk._gk_distribution_mask(actions, frames), dtype=bool)
pointers = link_actions_to_frames(actions, frames)[0]
geom = resolve_gk_geometry(actions, frames=frames, links=pointers, distrust_native_origin=distrust)
out = pd.DataFrame({"is_gk_distribution": in_scope}, index=actions.index)
for new, old in (("xt_gk_origin_x", "origin_x"), ("xt_gk_origin_y", "origin_y"), ("xt_gk_dest_x", "dest_x"),
                 ("xt_gk_dest_y", "dest_y")):
    out[new] = np.where(in_scope, geom[old].to_numpy(dtype=float), np.nan)
for new, old in (("xt_gk_origin_source", "origin_source"), ("xt_gk_dest_source", "dest_source")):
    out[new] = np.where(in_scope, geom[old].to_numpy(dtype=object), None)
out.to_parquet(spec["output"])
print(json.dumps({"pid": os.getpid(), "module_file": os.path.realpath(_xt_gk.__file__)}))
"""


def _records(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for rec in frame[list(COLUMNS)].to_dict(orient="records"):
        rows.append(
            {
                k: (
                    None
                    if (isinstance(v, float) and math.isnan(v)) or v is None
                    else (bool(v) if k == COLUMNS[0] else v)
                )
                for k, v in rec.items()
            }
        )
    return rows


def generate(work: pathlib.Path) -> dict:
    """Run v1 on both fixture matches; return the JSON document."""
    from scripts._old_checkout import checkout_outside, run_old_program
    from tests.xtgk._gk_geometry_fixture import distrusted_match, trusted_match

    checkout = checkout_outside(V1_COMMIT, work)
    matches = {}
    for name, (actions, frames) in (("trusted", trusted_match()), ("distrusted", distrusted_match())):
        paths = {k: work / f"{name}_{k}.parquet" for k in ("actions", "frames", "output")}
        actions.to_parquet(paths["actions"])
        frames.to_parquet(paths["frames"])
        run_old_program(
            checkout,
            _V1_PROGRAM,
            {"checkout": str(checkout), **{k: str(v) for k, v in paths.items()}},
            label="v1 GK-distribution geometry",
        )
        matches[name] = _records(pd.read_parquet(paths["output"]))
    return {"commit": V1_COMMIT, "columns": list(COLUMNS), "matches": matches}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        doc = generate(pathlib.Path(tmp))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
