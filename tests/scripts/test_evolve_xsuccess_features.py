"""`scripts/evolve_xsuccess_features.py` as an ADR-128 pipeline (refit 4.144.0: the HF move).

The pipeline does what the script's main could do: the END-FREE eval dataset from the open data, the seed's
held-out fitness, and the fitness of one candidate feature module with its verdict. The OpenEvolve search was
never in the script (it ran on the box with the openevolve package and proposer API keys; the committed output is
the decision in `docs/research/xsuccess_vaep_adjusted/`), and it is not in the pipeline."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

import scripts.evolve_xsuccess_features as E

MODULE = "scripts.evolve_xsuccess_features"
WINNER = "docs/research/xsuccess_vaep_adjusted/evolved_logistic_winner.py"


def _run(tmp_path, *args) -> pathlib.Path:
    pytest.importorskip("statsbombpy")  # the open-data pin needs it (the test extras on CI; absent from some venvs)
    from scripts._toy_corpora import toy_session
    from tests._statsbombpy_guard import preserved_open_data_paths
    from tests.scripts._stage_harness import export, run_in_process

    # the in-process run pins the open-data revision in statsbombpy's config: restore it after the run
    with preserved_open_data_paths(), toy_session(MODULE, tmp_path / "data") as (data, env):
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            base = ["--competition-id", "43", "--season-id", "106"]
            ctx = run_in_process(E.PIPELINE, [*base, *args], store=tmp_path / "store", data_root=data)
            return export(ctx, tmp_path / "out")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def test_the_pipeline_scores_the_seed_and_a_candidate(tmp_path):
    out = _run(tmp_path, "--candidate", WINNER)
    assert sorted(f.name for f in out.iterdir()) == ["fitness.json", "provenance.json"]
    fitness = json.loads((out / "fitness.json").read_text(encoding="utf-8"))
    assert list(fitness) == ["seed", "candidate", "verdict"]  # the keys and order the main printed
    assert 0.0 < fitness["seed"]["logloss"] < 1.0 and fitness["seed"]["n_features"] > 0
    assert fitness["verdict"] in ("beats_seed", "keep_seed")
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["candidate"] == WINNER and len(prov["candidate_sha256"]) == 64
    assert prov["n_matches"] >= 2 and prov["n_rows"] > 0


def test_without_a_candidate_only_the_seed_is_scored(tmp_path):
    fitness = json.loads((_run(tmp_path) / "fitness.json").read_text(encoding="utf-8"))
    assert list(fitness) == ["seed"]


def test_a_candidate_that_reads_the_end_fails_its_unit(tmp_path):
    """The END-BLIND guard holds in the pipeline: a candidate that reads end_x is refused, never scored."""
    from tests.scripts._stage_harness import StageIncompleteError

    leaky = tmp_path / "leaky.py"
    leaky.write_text(
        "import numpy as np\n\n\ndef xsuccess_features(actions):\n"
        "    end = actions['end_x'] if 'end_x' in actions else actions['start_x']\n"
        "    return np.column_stack([actions['start_x'], end])\n",
        encoding="utf-8",
    )
    with pytest.raises(StageIncompleteError):
        _run(tmp_path, "--candidate", str(leaky))
    errors = [json.loads(f.read_text(encoding="utf-8"))["error"] for f in (tmp_path / "store").rglob("*.failed.json")]
    assert errors and all("NOT end-blind" in e for e in errors)


def test_a_failed_match_is_counted_and_the_rest_are_scored(tmp_path, monkeypatch):
    """As the legacy `for_each` pass did: a match that fails is recorded (``n_failed``); the fitness uses the rest."""
    real = E.onball_inputs_for_match

    def flaky(actions, match_id):
        if str(match_id) == "7298":
            raise ValueError("planted failure")
        return real(actions, match_id)

    monkeypatch.setattr(E, "onball_inputs_for_match", flaky)
    out = _run(tmp_path)
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["n_failed"] == 1 and prov["n_matches"] == prov["n_attempted"] - 1
    assert json.loads((out / "fitness.json").read_text(encoding="utf-8"))["seed"]["n_features"] > 0


def test_the_candidate_bytes_join_the_token():
    """Another candidate file is another result: its sha256 is a declared input of the fitness stage."""
    a = E._declare_fitness({"candidate": WINNER})
    b = E._declare_fitness({"candidate": "docs/research/xsuccess_vaep_adjusted/evolved_xgboost_winner.py"})
    assert a != b and E._declare_fitness({"candidate": None})["candidate_sha256"] is None


def test_the_fitness_model_runs_single_threaded(monkeypatch):
    """ADR-128 units are single-threaded: the fitness model is fit with n_jobs=1."""
    import pandas as pd
    import xgboost as xgb

    seen = []

    class Spy(xgb.XGBClassifier):
        def __init__(self, **kwargs):
            seen.append(kwargs.get("n_jobs"))
            super().__init__(**kwargs)

    monkeypatch.setattr(xgb, "XGBClassifier", Spy)
    rows = pd.DataFrame(
        {
            "game_id": [str(g) for g in range(4) for _ in range(30)],
            "period_id": 1,
            "type_id": [0, 1, 2] * 40,
            "bodypart_id": 0,
            "start_x": [float(i % 100) for i in range(120)],
            "start_y": [float(i % 60) for i in range(120)],
            "time_seconds": [float(i) for i in range(120)],
            "success": [i % 3 != 0 for i in range(120)],
        }
    ).astype({"success": int})
    from silly_kicks.xsuccess._features import xsuccess_features

    E.evaluate_candidate(xsuccess_features, rows)
    assert seen and set(seen) == {1}
