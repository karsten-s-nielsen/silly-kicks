import math
import pathlib

import pytest

from scripts.hf_jobs import registry as reg
from scripts.hf_jobs.headtohead import (
    EvalDataUnavailableError,
    build_eval,
    scorer_for,
    stamp,
    synthetic_bundle,
)
from tests.spadl.test_goals import _SHOOTOUT_MATCH, _match_rows

REPO = pathlib.Path(__file__).resolve().parents[3]


def test_the_xg_alone_has_no_committed_model():
    # The library ships no fitted xG model (ADR-152), so there is nothing to compare a new fit with.
    assert [n for n, spec in reg.trainer_specs().items() if not spec.weights_paths] == ["xg"]


@pytest.mark.parametrize("name", sorted(n for n, spec in reg.trainer_specs().items() if spec.weights_paths))
def test_every_trainer_has_a_feasible_scorer(name):
    # Scoring PATH proof: load the COMMITTED model as BOTH operands on an injected synthetic bundle ->
    # finite, equal paired scalar. Proves load + predict + metric + fold is feasible per trainer at build
    # time, with no corpus / statsbombpy. (The REAL bundle comes from build_eval at P1; see below.)
    spec = reg.get(name)
    committed = REPO / "silly_kicks" / spec.weights_paths[0]
    scorer = scorer_for(name)
    assert scorer is not None, name
    out = scorer(committed, committed, synthetic_bundle(name, committed))
    m = spec.primary_metric
    c, f = out[f"committed_{m}"], out[f"fresh_{m}"]
    assert math.isfinite(c) and math.isfinite(f) and c == pytest.approx(f)


def test_build_eval_is_fail_loud_without_data(monkeypatch):
    # The job must NEVER score the head-to-head on synthetic data (that would make the floor vacuous).
    # A public trainer whose source is unreachable and an owner trainer with no corpus must both RAISE,
    # not fall back. We FORCE the public unreachable condition (statsbombpy absent, as on CI) rather than
    # leaning on the ambient env: if statsbombpy happens to be installed with network, the real builder
    # would fetch live open data, so this would otherwise pass on CI yet fail (with a download) locally.
    from scripts.hf_jobs import headtohead as hh

    def _unreachable() -> None:
        raise EvalDataUnavailableError("statsbombpy unavailable (simulated)")

    monkeypatch.setattr(hh, "_require_statsbombpy", _unreachable)
    with pytest.raises(EvalDataUnavailableError):
        build_eval("win_probability", None, certification="public")
    # Owner trainer with no staged corpus -> raise (deterministic, offline).
    with pytest.raises(EvalDataUnavailableError):
        build_eval("ghost_gk", None, certification="owner")


@pytest.mark.repo_guard
def test_cli_e2e_writes_pair_plus_stamp_and_floor_admits(tmp_path, monkeypatch):
    # End-to-end of the IN-JOB step: main() -> build_eval -> scorer -> merge pair + stamp into metrics.json
    # -> floor ADMITS (committed == fresh). build_eval is monkeypatched to inject a synthetic bundle so the
    # merge/stamp/floor chain runs locally (the real build_eval needs statsbombpy/corpus; P1).
    import json
    import sys

    from scripts.hf_jobs import floor, headtohead

    spec = reg.get("win_probability")
    committed = str(REPO / "silly_kicks" / spec.weights_paths[0])
    monkeypatch.setattr(
        headtohead,
        "build_eval",
        lambda name, corpus_dir, **_kw: synthetic_bundle(name, pathlib.Path(committed)),
    )
    mj = tmp_path / "metrics.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "headtohead",
            "win_probability",
            "--committed-dir",
            committed,
            "--fresh-dir",
            committed,
            "--metrics-json",
            str(mj),
            "--certification",
            "public",
        ],
    )
    headtohead.main()
    data = json.loads(mj.read_text())
    assert "training_platform" in data and "sklearn_version" in data
    assert f"committed_{spec.primary_metric}" in data and f"fresh_{spec.primary_metric}" in data
    ok, _ = floor.evaluate_spec(spec, data)
    assert ok is True  # committed == fresh -> no regression -> admits


def test_stamp_has_platform_and_versions():
    s = stamp()
    assert "training_platform" in s and "sklearn_version" in s


def test_flat_tc3_public_eval_reads_eval_rows(tmp_path, monkeypatch):
    """HFU spec 14.4: an xshot/xcross public head-to-head scores the extract rows of the run itself
    (``--eval-rows``): no corpus directory, no re-extraction."""
    import numpy as np
    import pandas as pd

    from scripts.hf_jobs import headtohead as H
    from scripts.train_xshot_occurrence import _feature_names

    names = _feature_names("position_only")
    rows = pd.DataFrame({n: np.arange(3, dtype=float) for n in names}).assign(_y=[0, 1, 0], _group=["g1", "g1", "g2"])
    path = tmp_path / "rows.parquet"
    rows.to_parquet(path)

    def _no_corpus(*_a, **_k):
        raise AssertionError("no corpus read")

    monkeypatch.setattr(H, "_owner_shards", _no_corpus)
    b = H.build_eval("xshot_occurrence", None, certification="public", eval_rows=path, feature_set="position_only")
    assert list(b["features"].columns) == names
    assert b["y"].tolist() == [0, 1, 0] and b["groups"].tolist() == ["g1", "g1", "g2"]
    with pytest.raises(H.EvalDataUnavailableError):
        H.build_eval("xshot_occurrence", None, certification="public", eval_rows=None)


def test_final_winner_reads_the_library_rule_and_the_match_rows():
    # a match decided on penalties is a draw; an own goal on a bad touch is a goal for the other team
    from scripts.hf_jobs.headtohead import _final_winner

    assert _final_winner(_match_rows(_SHOOTOUT_MATCH)) == {"1": None}


def test_match_outcome_eval_row_reads_the_library_rule_and_the_match_rows():
    # the public eval of match_outcome_dependence: xG and the realized result of the match rows only
    import numpy as np

    from scripts.train_match_outcome_dependence import _match_outcome_eval_row

    row = _match_outcome_eval_row(_match_rows(_SHOOTOUT_MATCH), home=1)
    assert row is not None
    home_pmf, _away_pmf, home_win = row
    assert home_win == 0.0  # 1-1: no home win, whatever the shoot-out
    k = np.arange(16)
    assert np.isclose(float((k * home_pmf).sum()), 0.4, atol=1e-3)  # the Poisson mean is the match xG (0.4)
    unknown = _match_rows(_SHOOTOUT_MATCH)
    unknown.loc[0, "xg"] = np.nan
    assert _match_outcome_eval_row(unknown, home=1) is None  # a shot with no xG is no shot of 0 (ADR-152)
