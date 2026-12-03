import math
import pathlib

import pytest

from scripts.hf_jobs import registry as reg
from scripts.hf_jobs.headtohead import (
    SCORERS,
    EvalDataUnavailableError,
    build_eval,
    stamp,
    synthetic_bundle,
)

REPO = pathlib.Path(__file__).resolve().parents[3]


#: The trainers adopted by a head-to-head; a trainer with no committed model (the library xG ships none) declares
#: ``headtohead=False`` and has no scorer to prove.
_HEADTOHEAD = sorted(n for n, s in reg.REGISTRY.items() if s.headtohead)


def test_the_head_to_head_population_is_every_adopted_trainer():
    assert _HEADTOHEAD and set(_HEADTOHEAD) == {n for n, s in reg.REGISTRY.items() if s.adopted and s.headtohead}
    assert "xg" not in _HEADTOHEAD  # the library xG: no committed model, no head-to-head


@pytest.mark.parametrize("name", _HEADTOHEAD)
def test_every_trainer_has_a_feasible_scorer(name):
    # Scoring PATH proof: load the COMMITTED model as BOTH operands on an injected synthetic bundle ->
    # finite, equal paired scalar. Proves load + predict + metric + fold is feasible per trainer at build
    # time, with no corpus / statsbombpy. (The REAL bundle comes from build_eval at P1; see below.)
    spec = reg.REGISTRY[name]
    committed = REPO / "silly_kicks" / spec.weights_paths[0]
    out = SCORERS[name](committed, committed, synthetic_bundle(name, committed))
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


def test_the_job_writes_pair_plus_stamp_and_floor_admits(tmp_path, monkeypatch):
    # End to end of the HF job (owner ruling 24): the pipeline reads the fresh bundle from its campaign inputs ->
    # build_eval -> scorer -> pair + stamp in headtohead.json -> floor ADMITS (committed == fresh). build_eval is
    # monkeypatched to inject a synthetic bundle (the real one reads the open-data snapshot the job mounts).
    import hashlib
    import json

    from scripts import _driver_sources as dsrc
    from scripts.hf_jobs import floor, headtohead
    from tests.scripts._stage_harness import export, run_in_process

    spec = reg.REGISTRY["win_probability"]
    committed = REPO / "silly_kicks" / spec.weights_paths[0]
    run = tmp_path / "campaign" / "rk1" / "assemble" / "g1" / "_output.files"
    run.mkdir(parents=True)
    decl = []
    for f in sorted(committed.iterdir()):
        if f.is_file():
            (run / f.name).write_bytes(f.read_bytes())
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            decl.append(
                {
                    "root": str(tmp_path / "campaign"),
                    "run_key": "rk1",
                    "path": f"assemble/g1/_output.files/{f.name}",
                    "sha256": sha,
                }
            )
    monkeypatch.setenv(dsrc.CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setattr(headtohead, "build_eval", lambda name, corpus_dir, **_kw: synthetic_bundle(name, committed))
    ctx = run_in_process(
        headtohead.PIPELINE, ["--trainer", "win_probability"], store=tmp_path / "store", data_root=tmp_path
    )
    data = json.loads((export(ctx, tmp_path / "out") / "headtohead.json").read_text(encoding="utf-8"))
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


def _match_rows(rows, *, game_id=1):
    """SPADL rows ``(period, t, team, type_name, result_name, xg)`` of one match (the goal-rule fixtures)."""
    import pandas as pd

    from silly_kicks.spadl import config as spc

    return pd.DataFrame(
        [
            {"game_id": game_id, "action_id": i, "period_id": p, "time_seconds": t, "team_id": team,
             "player_id": 7, "type_id": spc.actiontype_id[ty], "result_id": spc.result_id[res], "bodypart_id": 0,
             "start_x": 80.0, "start_y": 34.0, "end_x": 90.0, "end_y": 34.0, "xg": xg}
            for i, (p, t, team, ty, res, xg) in enumerate(rows)
        ]
    )  # fmt: skip


#: A 1-1 match (a shot goal for team 1, an own goal on a bad touch by team 1 for team 2) decided on penalties.
_SHOOTOUT_MATCH = [
    (1, 100.0, 1, "shot", "success", 0.4),
    (1, 200.0, 2, "shot", "fail", 0.1),
    (2, 300.0, 1, "bad_touch", "owngoal", float("nan")),
    (5, 1.0, 1, "shot_penalty", "success", 0.76),
    (5, 2.0, 2, "shot_penalty", "fail", 0.76),
    (5, 3.0, 1, "shot_penalty", "success", 0.76),
]


def test_final_winner_reads_the_library_rule_and_the_match_rows():
    # a match decided on penalties is a draw; an own goal on a bad touch is a goal for the other team
    from scripts.hf_jobs.headtohead import _final_winner

    assert _final_winner(_match_rows(_SHOOTOUT_MATCH)) == {"1": None}


def test_match_outcome_eval_row_reads_the_library_rule_and_the_match_rows():
    # the public eval of match_outcome_dependence: xG and the realized result of the match rows only
    import numpy as np

    from scripts.hf_jobs.headtohead import _match_outcome_eval_row

    row = _match_outcome_eval_row(_match_rows(_SHOOTOUT_MATCH), home=1)
    assert row is not None
    home_pmf, away_pmf, home_win = row
    assert home_win == 0.0  # 1-1: no home win, whatever the shoot-out
    k = np.arange(16)
    assert np.isclose(float((k * home_pmf).sum()), 0.4, atol=1e-3)  # the Poisson mean is the match xG (0.4)
    assert np.isclose(float((k * away_pmf).sum()), 0.1, atol=1e-3)  # no shoot-out xG on the away side either
