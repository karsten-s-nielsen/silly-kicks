"""The §3.3 entanglement driver's corpus pass: units, resume, honest scope.

It used to walk ~81 matches serially, in memory, writing nothing until the end -- the exact shape
that lost an 8.7h power run to a single raise in the step afterwards. Since refit 4.144.0 it is an
ADR-128 pipeline: one unit per staged match (resumed on a crash), then one report unit over every
unit; the executor shards the units across workers, so the partition flags are gone.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pandas as pd
import pytest

import scripts.validate_xshot_causal as mod  # bare import: tests/scripts/ has NO __init__.py


def _opp(n: int, *, resolved: bool = True) -> pd.DataFrame:
    """A shard-shaped opportunity frame carrying the REGISTERED confounder set.

    Taken from `SHOT_ARM_CONFOUNDERS` + the config's `gk_block` rather than hand-listed, so a
    change to the registered design fails these tests loudly instead of leaving them passing
    against a column set the analysis no longer uses.
    """
    import numpy as np

    from silly_kicks.causal import SHOT_ARM_CONFOUNDERS, shot_arm_config

    rng = np.random.default_rng(0)
    # Explicit value type: the comprehension alone infers dict[str, NDArray[float64]], and the
    # updates below add bool/int/str columns -- which pyright rejects on the full-tree run.
    cols: dict[str, object] = {c: rng.normal(size=n) for c in SHOT_ARM_CONFOUNDERS}
    cols.update({c: rng.normal(size=n) for c in shot_arm_config({}).gk_block})
    cols.update(
        {
            "carrier_resolved": [resolved] * n,
            "Z": ([0, 1] * ((n // 2) + 1))[:n],
            "Y": ([0, 0, 1] * ((n // 3) + 1))[:n],
            "game_id": [f"g{i % 3}" for i in range(n)],
        }
    )
    return pd.DataFrame(cols)


def _unit(provider: str, match_id: str, df: pd.DataFrame) -> pd.DataFrame:
    """A unit result as `_work` returns it: the opportunities with their provider and match id."""
    return df.assign(provider=provider, match_id=match_id)


def _stage(tmp_path, providers=("gradientsports",), n_games: int = 1):
    """A staged tracking corpus of ``n_games`` matches (the frames are not read: the builder is stubbed)."""
    from scripts._toy_corpora import build_flat_corpus, stage_homes

    data = tmp_path / "data"
    stage_homes(build_flat_corpus(data / "tc", n_games=n_games, providers=providers, n_frames=4))
    return data


def _run(tmp_path, data, *args, prov=None):
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(mod.PIPELINE, ["--dataset", "tc", *args], store=tmp_path / "store", data_root=data, prov=prov)
    return json.loads((export(ctx, tmp_path / "out") / "metrics.json").read_text(encoding="utf-8"))


def _stub_builder(monkeypatch, frames: Sequence[pd.DataFrame | Exception], calls: list | None = None):
    """`build_opportunities` gives the next of ``frames`` per match (a raise for an Exception entry)."""
    import silly_kicks.causal.opportunities as opp

    it = iter(frames)

    def fake(*_a, **_k):
        if calls is not None:
            calls.append("build")
        nxt = next(it)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    monkeypatch.setattr(opp, "build_opportunities", fake)


def test_the_reduce_concatenates_every_unit_in_key_order():
    got = mod._reduce({("gradientsports", "2"): _unit("gradientsports", "2", _opp(6)),
                       ("gradientsports", "1"): _unit("gradientsports", "1", _opp(4))}, None)  # fmt: skip
    assert len(got) == 10
    assert list(got["match_id"][:4]) == ["1"] * 4  # sorted-key reduce, not completion order


def test_the_reduce_of_no_unit_is_an_empty_frame_not_a_crash():
    assert mod._reduce({}, None).empty


def test_an_EMPTY_shard_is_distinct_from_an_ABSENT_one(tmp_path, monkeypatch, spy_analyze):
    """Absent means "not yet run"; present-and-empty means "run, produced nothing". Conflating them
    makes every resume recompute the barren matches forever: a unit with NO opportunity is done, a
    second run does not rebuild it, and it contributes no rows."""
    data = _stage(tmp_path)
    calls: list[str] = []
    _stub_builder(monkeypatch, [_opp(0)], calls)
    m = _run(tmp_path, data)
    assert calls == ["build"] and m["corpus"]["n_shards"] == 1 and m["corpus"]["n_opportunities"] == 0
    _run(tmp_path, data)
    assert calls == ["build"], "a resume rebuilt a unit that ran and produced nothing"


def test_provider_survives_the_round_trip_rather_than_being_parsed_from_the_key(monkeypatch):
    """`coverage` is keyed on provider. Re-deriving it by splitting the unit key on "__" would
    mis-split any provider containing that separator -- so it is stored as a column."""
    import types

    _stub_builder(monkeypatch, [_opp(2)])
    item = types.SimpleNamespace(provider="grad__ients", match_id="1", frames=None, actions=None, home_team_id="5")
    assert set(mod._work(item, None)["provider"]) == {"grad__ients"}


@pytest.fixture
def spy_analyze(monkeypatch):
    """Replace the 200-replicate placebo analysis with a spy.

    These tests assert SCOPE and PROVENANCE, not the entanglement math (which has its own tests).
    Running the real analysis cost 35s and proved nothing extra -- while the spy additionally
    captures the frame handed over, so the eligibility wiring is checked rather than assumed.
    """
    seen = {}

    def _fake(opp, *, seed=0, n_seeds=200):
        seen["opp"] = opp.copy()
        # Deliberately NOT "ok": `_render` branches on that and would demand the full metric key
        # set a stub cannot honestly supply. These tests assert the metrics dict, not the report.
        return {"status": "stubbed", "n_opportunities": len(opp)}

    monkeypatch.setattr(mod, "analyze", _fake)
    return seen


def test_analysis_records_the_CORPUS_SCOPE_it_actually_saw(tmp_path, monkeypatch, spy_analyze):
    """A metrics.json that does not say how much of the corpus it covered is the same defect as a
    manifest reporting one partition's totals as if they were the whole."""
    data = _stage(tmp_path)
    _stub_builder(monkeypatch, [_opp(4)])
    m = _run(tmp_path, data, "--carrier-coverage-min", "0.5")
    assert m["corpus"] == {
        "n_matches": 1,
        "n_opportunities": 4,
        "n_partitions": 1,
        "n_shards": 1,
        "commit_consistent": True,
    }


def test_only_carrier_resolved_rows_of_ELIGIBLE_providers_reach_the_analysis(spy_analyze):
    """The eligibility filter is what the carrier-coverage gate exists to enforce; a rewrite that
    quietly passed everything through would still satisfy the scope assertions."""
    allopp = mod._reduce({("gradientsports", "1"): _unit("gradientsports", "1", _opp(4, resolved=True)),
                          ("skillcorner", "2"): _unit("skillcorner", "2", _opp(6, resolved=False))}, None)  # fmt: skip
    m = mod.coverage_and_analysis(allopp, ["gradientsports", "skillcorner"], carrier_min=0.5, seed=0)
    assert m["coverage"]["gradientsports"]["included"] is True
    assert m["coverage"]["skillcorner"]["included"] is False  # 0.0 coverage -> excluded
    assert set(spy_analyze["opp"]["provider"]) == {"gradientsports"}
    assert len(spy_analyze["opp"]) == 4


def test_the_report_records_the_run_tree_state_both_ways(tmp_path, monkeypatch, spy_analyze):
    """A dirty run is reported dirty and a clean one clean, or the flag is decoration. Units built on a dirty tree
    are never reused by a clean run: the stage token digests the code identity (a dirty tree's is its content hash),
    so the report's provenance is the provenance of every unit it read."""
    from tests.scripts._stage_harness import PROV

    for dirty in (True, False):
        run = tmp_path / str(dirty)
        data = _stage(run)
        _stub_builder(monkeypatch, [_opp(4)])
        prov = {**PROV, "dirty": dirty, "tree_state": "dirty" if dirty else "clean"}
        assert _run(run, data, prov=prov)["run_tree_dirty"] is dirty


def test_a_partial_corpus_writes_no_corpus_looking_metrics(tmp_path, monkeypatch, spy_analyze):
    """A run whose units are not all done must not emit a metrics.json indistinguishable from a
    full-corpus one: the report waits for every unit, and a failed unit stops the run before it."""
    from tests.scripts._stage_harness import StageIncompleteError

    data = _stage(tmp_path, n_games=2)
    _stub_builder(monkeypatch, [_opp(4), RuntimeError("a match that fails")])
    with pytest.raises(StageIncompleteError, match="matches"):
        _run(tmp_path, data)
    assert not (tmp_path / "out").exists()


def test_cluster_key_distinguishes_providers_sharing_a_game_id():
    """This arm POOLS providers and `game_id` is unique only WITHIN one. A `game_id`-only key
    would fuse gradientsports int 123 with skillcorner str "123" into a single cluster."""
    import pandas as pd

    opp = pd.DataFrame({"provider": ["gradientsports", "skillcorner"], "game_id": [123, "123"]})
    keys = mod._cluster_key(opp)
    assert keys[0] != keys[1], "two providers' matches collapsed into one cluster"


def test_cluster_key_falls_back_to_game_id_without_a_provider_column():
    """Single-provider callers -- and every pre-existing test -- keep the previous key exactly."""
    import numpy as np
    import pandas as pd

    opp = pd.DataFrame({"game_id": ["g1", "g2", "g1"]})
    assert np.array_equal(mod._cluster_key(opp), np.array(["g1", "g2", "g1"]))
