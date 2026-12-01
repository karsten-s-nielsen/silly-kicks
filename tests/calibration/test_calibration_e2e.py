import math
import os
import tempfile
from pathlib import Path

import pytest

from tests._staged_source import load_matches

pytestmark = pytest.mark.e2e

_PUBLIC = "test-token-pining-for-the-data"


def _tmp_db():
    return Path(tempfile.mkdtemp()) / "e2e_stage1.db"


def _first_matches(provider: str, n: int, tracking_limit: int) -> list[tuple]:
    """The first ``n`` matches of ``provider`` as ``(provider, match_id, actions, frames, home)``: the staged tracking
    corpus in the data-test job, else pining's public listing with the public token (owner rulings 72, 79)."""
    return list(load_matches(providers=[provider], max_per_provider=n, tracking_limit=tracking_limit, token=_PUBLIC))


def _run_stage1(provider, n_matches):
    from scripts.calibrate_tracking_defaults import run_stage

    fold = {}
    for prov, _mid, actions, frames, home in _first_matches(provider, n_matches, tracking_limit=400):
        fold.setdefault(prov, []).append((actions, frames, home))
    result, _objective = run_stage(
        stage=1,
        fold=fold,
        n_trials=2,
        seed=42,
        store_path=str(_tmp_db()),
        xt=None,
        carrier_params=None,
        objective_id="test-objective",
    )
    assert result.best is not None
    assert 0.0 <= result.best.metrics["carrier_accuracy"] <= 1.0


def test_stage1_e2e_skillcorner_public():
    # SkillCorner is public on pining; the first two matches of the listing (staged: of the corpus).
    _run_stage1("skillcorner", 2)


def test_stage2_e2e_skillcorner_public():
    # M7: the load-bearing CachedObjective (frozen xT + per-fold XGB + invariant/patch split)
    # exercised on REAL data — where H1/H2/NaN/fold-skip surprises actually surface.
    from scripts.calibrate_tracking_defaults import run_stage
    from silly_kicks.calibration._xt import fit_frozen_xt

    loaded = [(a, f, h) for _p, _mid, a, f, h in _first_matches("skillcorner", 3, tracking_limit=600)]
    assert len(loaded) == 3
    fold = {"skillcorner": loaded[:2]}
    # Frozen xT fit on a DISJOINT 3rd match (zero overlap with the 2 calibration matches).
    corpus_actions = loaded[2][0]
    xt = fit_frozen_xt(corpus_actions, exclude_match_ids=set(), match_id_col="game_id", source="e2e")
    result, _objective = run_stage(
        stage=2,
        fold=fold,
        n_trials=2,
        seed=42,
        store_path=str(_tmp_db()),
        xt=xt,  # the FrozenXt artifact (same object the CLI passes); the objective unwraps .xt
        carrier_params={"tolerance_m": 3.0, "beta": 0.5, "gamma": 1.0},
        objective_id="test-objective",
    )
    assert result.best is not None
    assert math.isfinite(result.best.metrics["brier"])


@pytest.mark.skipif(not os.environ.get("RUN_HEAVY_E2E"), reason="IDSSE tracking is ~419 MB/match; set RUN_HEAVY_E2E=1")
def test_stage1_e2e_idsse_public():
    # IDSSE is public on pining as of 2026-05-29 (DFL/Sportec XML; heavy download).
    _run_stage1("idsse", 1)
