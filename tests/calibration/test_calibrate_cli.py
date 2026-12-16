"""TF-24 calibrate CLI arg parsing + fold-loader threading (plan Task 9b).

The local TF-24 sweep OOMs when the loader pulls all matches at full tracking
depth; these flags bound memory. Verify ``--match-ids`` parsing and that
``_load_fold`` threads ``match_ids`` / ``tracking_limit`` / ``max_per_provider``
into ``load_matches`` instead of the old hardcoded ``match_ids=None``.
"""

from __future__ import annotations

import json
import types

import pandas as pd
import pytest

import scripts.calibrate_tracking_defaults as C
from scripts._item_outcome import Load


def _actions(game_id):
    return pd.DataFrame({"action_id": [1, 2], "game_id": [game_id, game_id]})


def _frames(game_id):
    return pd.DataFrame({"frame_id": [1, 2], "game_id": [game_id, game_id], "is_ball": [True, False]})


def test_game_id_guard_passes_when_consistent():
    # Consistent game_id (string or int) on both sides -> no raise.
    C._assert_match_game_id_consistent("idsse", "M1", _actions("DFL-MAT-1"), _frames("DFL-MAT-1"))
    C._assert_match_game_id_consistent("gradientsports", "10502", _actions(10502), _frames(10502))


@pytest.mark.parametrize(
    "a_id, f_id",
    [
        (None, "DFL-MAT-1"),  # defensive: a None-vs-value game_id mismatch must still fail loud.
        # (The IDSSE spadl_kloppy path historically left actions game_id None; the PR-S95 native DFL
        # re-route now derives game_id from match_id on BOTH sides -> IDSSE is consistent. The guard
        # stays as a generic safety net against any future drop-causing mismatch.)
        ("DFL-MAT-1", "DFL-MAT-2"),  # genuine value mismatch
    ],
)
def test_game_id_guard_raises_on_mismatch(a_id, f_id):
    # A game_id mismatch silently drops the whole match from every tracking-feature join; the guard
    # must fail loud rather than let the provider be quietly excluded by signal_sanity.
    with pytest.raises(ValueError, match="game_id"):
        C._assert_match_game_id_consistent("idsse", "M1", _actions(a_id), _frames(f_id))


def test_load_fold_raises_on_game_id_mismatch(monkeypatch):
    # _load_fold must invoke the guard so a mismatched match aborts the sweep up front.
    import scripts._loader_pining as L

    monkeypatch.setattr(
        L, "load_matches", lambda **k: iter([("idsse", "M1", _actions(None), _frames("DFL-MAT-1"), "H")])
    )
    args = types.SimpleNamespace(
        source="pining", providers=["idsse"], match_ids=None, tracking_limit=None, max_matches_per_provider=None
    )
    with pytest.raises(ValueError, match="game_id"):
        C._load_fold(args)


def test_parse_match_ids_repeatable():
    out = C._parse_match_ids(["gradientsports:10517,10519", "idsse:M1"])
    assert out == {"gradientsports": ["10517", "10519"], "idsse": ["M1"]}


def test_parse_match_ids_none():
    assert C._parse_match_ids(None) is None
    assert C._parse_match_ids([]) is None


def test_parse_match_ids_rejects_malformed():
    with pytest.raises(ValueError, match="PROVIDER:id1"):
        C._parse_match_ids(["gradientsports"])  # no ':ids'


def test_load_fold_threads_memory_bounds(monkeypatch):
    captured = {}

    acts, frms = _actions("10517"), _frames("10517")  # consistent game_id passes the fold guard

    def _fake_load_matches(**kwargs):
        captured.update(kwargs)
        return iter([("gradientsports", "10517", acts, frms, "H")])

    import scripts._loader_pining as L

    monkeypatch.setattr(L, "load_matches", _fake_load_matches)
    args = types.SimpleNamespace(
        source="pining",
        providers=["gradientsports"],
        match_ids=["gradientsports:10517"],
        tracking_limit=200,
        max_matches_per_provider=3,
    )
    fold, used_ids = C._load_fold(args)

    assert captured["match_ids"] == {"gradientsports": ["10517"]}
    assert captured["tracking_limit"] == 200
    assert captured["max_per_provider"] == 3
    assert captured["providers"] == ["gradientsports"]
    assert used_ids == {"gradientsports": ["10517"]}
    assert len(fold["gradientsports"]) == 1
    a, f, h = fold["gradientsports"][0]
    assert h == "H" and a is acts and f is frms


# ---------------------------------------------------------------------------
# Task 5: Stage 2 consumes {beta, gamma}, sources tolerance_m from the constant,
# and refuses an upstream selection artifact that lacks provenance or was
# produced from a dirty tree.
# ---------------------------------------------------------------------------


def test_carrier_selection_sources_tolerance_m_and_validates(tmp_path):
    f = tmp_path / "carrier_selected.json"
    f.write_text(json.dumps({"beta": 0.0, "gamma": 0.25, "run_commit": "abc", "run_tree_dirty": False}))
    params = C._load_carrier_selection(f)
    assert params == {"tolerance_m": 3.0, "beta": 0.0, "gamma": 0.25}


def test_carrier_selection_refuses_missing_provenance(tmp_path):
    f = tmp_path / "carrier_selected.json"
    f.write_text(json.dumps({"beta": 0.0, "gamma": 0.25}))  # no run_commit
    with pytest.raises(ValueError, match="provenance"):
        C._load_carrier_selection(f)


def test_carrier_selection_refuses_dirty_upstream(tmp_path):
    f = tmp_path / "carrier_selected.json"
    f.write_text(json.dumps({"beta": 0.0, "gamma": 0.25, "run_commit": "abc", "run_tree_dirty": True}))
    with pytest.raises(ValueError, match="dirty"):
        C._load_carrier_selection(f)


# ---------------------------------------------------------------------------
# The held-out xT corpus is an EVENTS-ONLY, refs-based, resume-before-load pass
# (ADR-052 D14 / spec section 7 generation move): it excludes calib_ids, routes
# through the admitted events_only_loader, and an S1-excluded match is a marker.
# ---------------------------------------------------------------------------


def _xt_actions():
    return pd.DataFrame({c: [1.0] for c in C._XT_COLS})


def test_load_xt_corpus_pining_excludes_calib_and_loads_events_only(monkeypatch, tmp_path):
    import scripts._events_admission as adm
    import scripts._loader_pining as L

    refs = [L.MatchRef("gradientsports", m, {}) for m in ("cal1", "h1", "h2")]
    loaded: list = []

    def _fake_eol(rs, *, cache_dir=None, allow_unmeasured=False, artifact_path=None):
        def _load(ref):
            loaded.append(ref.key)
            return L.LoadedMatch(ref.provider, ref.match_id, _xt_actions(), None, "H", None, None)

        return Load(_load, None), types.SimpleNamespace(digest=None, unmeasured_admitted=())

    monkeypatch.setattr(L, "list_match_refs", lambda *, providers, **kw: refs)
    monkeypatch.setattr(adm, "events_only_loader", _fake_eol)
    args = types.SimpleNamespace(
        providers=["gradientsports"], report_out=str(tmp_path / "r"), cache_dir=None, allow_unmeasured=False
    )

    corpus, ids = C._load_xt_corpus_pining(args, calib_ids={"cal1"})
    assert ("gradientsports", "cal1") not in loaded  # calib match excluded, never loaded
    assert set(loaded) == {("gradientsports", "h1"), ("gradientsports", "h2")}
    assert ids == {"h1", "h2"}
    assert len(corpus) == 2


def test_load_xt_corpus_pining_s1_excluded_match_is_a_marker_not_corpus(monkeypatch, tmp_path):
    import scripts._events_admission as adm
    import scripts._loader_pining as L

    refs = [L.MatchRef("skillcorner", m, {}) for m in ("h1", "h2")]

    def _fake_eol(rs, *, cache_dir=None, allow_unmeasured=False, artifact_path=None):
        def _load(ref):
            if ref.match_id == "h2":  # the S1 admission gate refuses it
                raise L.MatchExcluded("S1 geometry", details={"player_off_pitch_rate": 0.0, "ball_off_pitch_rate": 0.0})
            return L.LoadedMatch(ref.provider, ref.match_id, _xt_actions(), None, "H", None, None)

        return Load(_load, None), types.SimpleNamespace(digest="ADM", unmeasured_admitted=())

    monkeypatch.setattr(L, "list_match_refs", lambda *, providers, **kw: refs)
    monkeypatch.setattr(adm, "events_only_loader", _fake_eol)
    args = types.SimpleNamespace(
        providers=["skillcorner"], report_out=str(tmp_path / "r"), cache_dir=None, allow_unmeasured=False
    )

    corpus, ids = C._load_xt_corpus_pining(args, calib_ids=set())
    assert ids == {"h1"}  # the excluded h2 is a marker, absent from the corpus
    assert len(corpus) == 1
    generation = next(p for p in (tmp_path / "r_xt_corpus_shards").iterdir() if p.is_dir())
    assert (generation / "skillcorner__h2.excluded.json").is_file()
