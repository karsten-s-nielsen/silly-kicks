"""Group E's production-scale oracle: the checks (refit 4.144.0, owner ruling 55; spec
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md section 6, last bullet, and section 7).

Over the store of a finished run, the last stages of a group E pipeline run a second time with the read projection
swapped for main's combine: every unit's long frame as it was stored, combined by `concat_categorical` (the twin of
main's one-share read; for D2 the rows of one variant, as main's per-variant shares held them; for the numerics
gate a plain concat of its units' aggregates, as main combined them), then the unchanged consumers. D1 also takes
main's reducers (the reference copy of 6eee84ce), with the release's weighted quantile on both sides: main's numpy
call sorts tied values in another order (owner ruling 59). The second run reads the store's own unit counts, stage
seconds and visibility records, and takes the run's provenance from the stored artifact, so each stage result must
equal the stored one byte for byte. The one exception is D2's objective ids: on a tree that is not clean each holds a
fresh nonce (provenance).

The pipeline golden tests run each check on their toy run (the ``goldens`` CI job), so a check cannot rot unseen;
``tests/oracles/test_coordination_production_oracle.py`` runs them on the full-corpus stores. There main's combine of
one D2 variant (966 matches, 39 million rows) took 11 minutes and 86.6 GB, and the D2 and D3 checks peak at 95 GB:
the DGX, one check at a time."""

from __future__ import annotations

import dataclasses
import io
import json
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
import pytest

import scripts.calibrate_coordination as d2
import scripts.derive_coordination_params as d1
import scripts.validate_coordination_numerics as dn
import scripts.validate_team_coordination as d3
from scripts import _coordination_projection as cp
from scripts._coordination_corpus import UNIT_TIMING, concat_categorical, split_tables
from scripts._stages import FileSet, RunContext, done_results

#: A D2 objective id: the digest of what the objective reads, with a fresh nonce on a tree that is not clean.
_OBJECTIVE_ID = re.compile(rb"calibrate_coordination:[0-9a-f]{16}(\+dirty-[0-9a-f]{32})?")


def main_frame(blobs: Iterable[bytes], variant: str | None = None) -> pd.DataFrame:
    """Main's combine of the units' long frames: `concat_categorical` over the units in the given order, each read
    whole from its stored parquet (``variant``: its rows of that variant only, a share of main's per-variant write)
    without the stage seconds main's shares did not hold. One unit at a time: no plain unit frame is held twice."""
    filters = [("variant", "==", variant)] if variant is not None else None
    return concat_categorical(
        pd.read_parquet(io.BytesIO(b), filters=filters, use_threads=False).drop(columns=[UNIT_TIMING], errors="ignore")
        for b in blobs
    )


def _unit_blobs(ctx: RunContext, stage: str) -> list[bytes]:
    """The blobs of ``stage``'s done units, in sorted key order (the store's own unit results)."""
    return cp.unit_blobs({k: v for k, v in done_results(ctx, stage).items() if isinstance(v, pd.DataFrame)})


def _as_the_run(ctx: RunContext, artifact: bytes) -> RunContext:
    """``ctx`` with the provenance the run wrote into ``artifact`` (its commit and tree state are not the test's)."""
    stored = json.loads(artifact)
    prov = {"commit": stored["run_commit"], "dirty": stored["run_tree_dirty"], "tree_state": stored["run_tree_state"]}
    return dataclasses.replace(ctx, prov={**prov, "tree_hash": stored.get("run_tree_hash")})


def _assert_same_files(again: FileSet, stored: FileSet, *, without=None) -> None:
    def shown(files) -> dict[str, bytes]:
        return {name: without.sub(b"<id>", data) if without else data for name, data in files.items()}

    got, want = shown(again.files), shown(stored.files)
    assert sorted(got) == sorted(want)
    for name in want:  # a whole-dict assert would print megabytes: name the file, then compare its bytes
        assert got[name] == want[name], f"{name}: main's combine gives another artifact than the stored run"


def check_derivation(ctx: RunContext) -> None:
    """D1: `_derivation` with main's reducers over main's combined occlusion frame writes the stored
    ``derivation.json`` and generated module. The copy's three own quantile calls take the release's quantile, as
    its live helpers do (owner ruling 59): with main's numpy call one CI bound of the full corpus differs."""
    from tests.oracles._reference import coordination_d1_reducers as ref

    stored = ctx.upstream("derivation")
    with pytest.MonkeyPatch.context() as mp:  # the old side only (spec section 6)
        mp.setattr(ref, "weighted_quantile", d1.weighted_quantile)
        mp.setattr(d1, "build_derivation", ref.build_derivation)
        mp.setattr(d1.OcclusionSource, "from_blobs", classmethod(lambda cls, blobs, buckets: main_frame(blobs)))
        again = d1._derivation("only", _as_the_run(ctx, stored.files["derivation.json"]))
    _assert_same_files(again, stored)


def check_report(ctx: RunContext) -> None:
    """D3: `_report` with main's `build_report` over main's combined metrics, stoppage and occlusion frames writes the
    stored ``metrics.json`` and ``report.md``."""
    stored = ctx.upstream("report")

    def mains(metrics_blobs, stoppage_blobs, _buckets, prov, *, stage_timing=None) -> dict:
        metrics, stoppage = main_frame(metrics_blobs), main_frame(stoppage_blobs)
        occlusion = main_frame(_unit_blobs(ctx, "occlusion"))
        return d3.build_report(metrics, stoppage, occlusion, prov, stage_timing=stage_timing)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(d3, "report_from_blobs", mains)
        again = d3._report("only", _as_the_run(ctx, stored.files["metrics.json"]))
    _assert_same_files(again, stored)


def check_numerics(ctx: RunContext) -> None:
    """The numerics gate: `_report` over main's combine of the units' aggregates writes the stored
    ``numerics_noflip.json``. Its reduce is no projection (each unit is one match's small comparison table), and main
    combined those tables plainly (`combine_workers` without ``categorical``): the units as ONE share is their concat
    in sorted key order."""
    stored = ctx.upstream("report")
    artifact = stored.files["numerics_noflip.json"]
    units = done_results(ctx, "numerics")
    mains = pd.concat([units[k] for k in sorted(units) if isinstance(units[k], pd.DataFrame)], ignore_index=True)
    upstream = RunContext.upstream
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RunContext, "upstream", lambda self, stage: mains if stage == "numerics" else upstream(self, stage))
        mp.setattr("scripts._provenance.git_tree_hash", lambda: json.loads(artifact)["run_tree_hash"])
        again = dn._report("only", _as_the_run(ctx, artifact))
    _assert_same_files(again, stored)


def _joint_read(joint) -> tuple[str, str]:
    """The stage and the variant main's `_joint_source` read for ``joint`` (6eee84ce): the joint pass when two or more
    parameters move, else the one moved preparation level's ``base``, else the baseline's variant."""
    if d2.needs_joint_pass(joint):
        return "joint", "joint"
    prep = [p for p in d2.PREPARATION_PARAMS if not np.isclose(joint[p], d2.BASELINE[p])]
    post = [p for p in d2.POST_PREPARATION_PARAMS if not np.isclose(joint[p], d2.BASELINE[p])]
    if prep:
        return d2._stage_name(d2._level_key(prep[0], joint[prep[0]])), "base"
    return d2._stage_name(d2.BASELINE_LEVEL), d2.variant_label(post[0], joint[post[0]]) if post else "base"


def check_calibration(ctx: RunContext) -> None:
    """D2: `_oat` with main's objective read (a level's units combined, one variant) gives the stored OAT history and
    joint point; `_confirm` with main's joint frame and `split_tables` of it writes the stored ``calibration.json``
    and generated module."""
    stored_oat, stored = ctx.upstream("oat"), ctx.upstream("confirm")
    run = _as_the_run(ctx, stored.files["calibration.json"])

    def level_frame(self, level: str, variant: str) -> pd.DataFrame:
        return main_frame(_unit_blobs(ctx, d2._stage_name(level)), variant)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(d2.CoordinationReliabilityObjective, "_read", level_frame)
        oat = d2._oat("only", run)
        stage, variant = _joint_read(oat["joint_point"])
        joint = main_frame(_unit_blobs(ctx, stage), variant)
        mp.setattr(d2, "objective_frame", lambda member: joint)
        mp.setattr(d2, "hypothesis_tables", lambda member: split_tables(joint))
        again = d2._confirm("only", run)

    def text(result) -> bytes:  # as the store writes a stage's JSON result
        return json.dumps(result).encode("utf-8")

    _assert_same_files(FileSet({"oat": text(oat)}), FileSet({"oat": text(stored_oat)}), without=_OBJECTIVE_ID)
    _assert_same_files(again, stored, without=_OBJECTIVE_ID)
