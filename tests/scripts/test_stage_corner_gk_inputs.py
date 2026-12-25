"""The staging of the extra inputs of ``validate_corner_gk``: which match gets a file, and what stops the run."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts import stage_corner_gk_inputs as S
from scripts._toy_corpora import CORNER_TOY_PROVIDERS, build_corner_corpus


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """The corner toy: two matches of each of three providers, with a pining listing and made tables."""
    out = build_corner_corpus(tmp_path / "corners")
    games = {
        p: [f.stem.split("__")[1] for f in sorted((out / "_actions").glob(f"{p}__*"))] for p in CORNER_TOY_PROVIDERS
    }
    listed = {p: [{"id": g, "date": "2024-10-05", "competition_name": p.upper()} for g in games[p]] for p in games}
    monkeypatch.setattr(S.lp, "_resolve_token", lambda _t: "none")
    monkeypatch.setattr(S.lp, "_list_matches", lambda p, _token, _base: listed[p])
    monkeypatch.setattr(
        S.lp,
        "list_match_refs",
        lambda *, providers, match_ids: [S.lp.MatchRef(p, g) for p in providers for g in match_ids[p]],
    )
    monkeypatch.setattr(S, "side_table", lambda ref, _root: pd.DataFrame({"game_id": [ref.match_id]}))
    return out, listed


def _run(out, tmp_path):
    S.main(["--out", str(out), "--cache-dir", str(tmp_path), "--allow-dirty"])


def test_each_match_gets_its_season_and_a_dfl_match_gets_no_table(staged, tmp_path):
    out, _listed = staged
    _run(out, tmp_path)
    units = {p.stem for p in (out / "_actions").iterdir()}
    assert {p.stem for p in (out / S.SIDE).iterdir()} == {u for u in units if not u.startswith("idsse")} != units
    seasons = json.loads((out / S.SEASONS).read_text(encoding="utf-8"))
    assert seasons == {u: [u.split("__")[0].upper(), "2024/2025"] for u in units}


def test_a_staged_match_that_is_not_listed_stops_the_run(staged, tmp_path):
    out, listed = staged
    listed["skillcorner"].pop()
    with pytest.raises(KeyError):
        _run(out, tmp_path)


def test_a_match_with_no_table_stops_the_run(staged, tmp_path, monkeypatch):
    out, _listed = staged
    asked = S.lp.list_match_refs
    monkeypatch.setattr(S.lp, "list_match_refs", lambda **kwargs: asked(**kwargs)[1:])
    with pytest.raises(SystemExit, match="1 staged matches have no file"):
        _run(out, tmp_path)
