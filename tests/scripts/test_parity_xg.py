"""ADR-128 W1N1-vs-W2N2 parity for `train_xg`: the open-data toy of four releases and the staged tracking corpus whose
`_home` records give the run-time hold-out (the library xG spec, section 5.4).

Non-vacuity: two shots units of one job run at once on two workers (`ran_concurrently`), and the toy's hold-out
is the planted one (one match by its release, one by a tracking unit; one same-date match listed)."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib

import pytest

pytest.importorskip("statsbombpy")
pytest.importorskip("xgboost")

from scripts._toy_corpora import TOY_PARAMS, toy_session
from tests.scripts._parity import outputs, plan, ran_concurrently, run_fanned, run_serial

MODULE = "scripts.train_xg"


def _artifact(out: pathlib.Path) -> dict[str, str]:
    """Every exported file by its relative path (the artifact nests ``geometric/`` and ``shot_context/``)."""
    return {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*"))
            if p.is_file()}  # fmt: skip


@pytest.mark.slow  # slow: 10 toy open-data matches, both shot-context forms, run twice (ADR-023)
def test_w1n1_equals_w2n2(tmp_path):
    args = list(TOY_PARAMS[MODULE])
    with toy_session(MODULE, tmp_path / "data") as (data, extra):
        env = {**os.environ, **extra}
        run_serial(MODULE, tmp_path / "s1", data, args, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", data, args, tmp_path / "o2", env=env)
        gens = {s["name"]: s["generation"] for s in plan(MODULE, tmp_path / "s2", data, args, env=env)["stages"]}
    assert outputs(tmp_path / "s1") == outputs(tmp_path / "s2")
    first = _artifact(tmp_path / "o1")
    assert first == _artifact(tmp_path / "o2")
    assert {"metrics.json", "geometric/model.json", "geometric/SHA256SUMS", "shot_context/model.json"} <= set(first)
    metrics = json.loads((tmp_path / "o1" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["held_out"] == [
        {"match_id": "910001", "reason": "competition", "units": []},
        {"match_id": "910013", "reason": "tracking", "units": ["gradientsports__9001"]},
    ]
    assert metrics["same_date"] == [  # the date and both sides' names as each source spells them
        {
            "match_id": "910014",
            "match_date": "2021-01-23",
            "sb_open_teams": ["Manchester City WFC", "Chelsea FCW"],
            "units": [{"stem": "gradientsports__9002", "teams": ["Nowhere United", "Elsewhere Town"]}],
        }
    ]
    assert metrics["evaluation_match_ids"] == ["910031", "910032"]
    assert len(metrics["fit_match_ids"]) == 7
    assert ran_concurrently(tmp_path / "s2", gens["shots"])  # equal-cost units: their finish order is chance
