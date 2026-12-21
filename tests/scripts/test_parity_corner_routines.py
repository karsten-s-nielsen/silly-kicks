"""ADR-128 W1N1-vs-W2N2 parity for `train_corner_routines` (TF-46; toy = the corner toy corpus)."""

from __future__ import annotations

import hashlib
import json
import pathlib

from scripts._toy_corpora import TOY_BUILDERS
from tests.scripts._parity import artifact, fanned_jobs, outputs, plan, run_fanned, run_serial
from tests.scripts._refit_way import assert_adoptable

MODULE = "scripts.train_corner_routines"
ARGS = ["--dataset", "toycorner"]


def _tree(out) -> dict[str, str]:
    root = pathlib.Path(out)
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_w1n1_equals_w2n2(tmp_path):
    data = TOY_BUILDERS[MODULE](tmp_path / "data")
    run_serial(MODULE, tmp_path / "s1", data, ARGS, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, ARGS, tmp_path / "o2")
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    assert artifact(tmp_path / "o1") == artifact(tmp_path / "o2")
    assert _tree(tmp_path / "o1") == _tree(
        tmp_path / "o2"
    )  # the two bundles are in folders: artifact() reads the top only
    gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, ARGS)["stages"]}
    assert fanned_jobs(tmp_path / "s2", gens["snapshots"]) == 2
    # non-vacuity: the toy gives runs of each provider, so both models are fit on the whole toy corpus
    zone, routine = ((tmp_path / "o1" / f / "metrics.json").read_bytes() for f in ("run_zone", "routine"))
    assert zone == routine  # one fit: each bundle carries its record
    verdicts = json.loads(zone)["verdicts"]
    assert verdicts["n_corners"] == 24
    assert verdicts["n_corners_with_runs"] == 24
    assert_adoptable(MODULE, tmp_path / "o1", tmp_path)
