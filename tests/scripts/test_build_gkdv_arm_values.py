"""TF-19 sign-off package: the GKDV arm-values pass feeding the §6.1 ICC power leg."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.build_gkdv_arm_values as mod  # bare import: tests/scripts/ has NO __init__.py


def _frames():
    """Two teams, one ball row, one frame."""
    rows = [
        {"game_id": 1, "period_id": 1, "frame_id": 10, "team_id": 5, "is_ball": False, "x": 20.0},
        {"game_id": 1, "period_id": 1, "frame_id": 10, "team_id": 6, "is_ball": False, "x": 80.0},
        {"game_id": 1, "period_id": 1, "frame_id": 10, "team_id": None, "is_ball": True, "x": 50.0},
        {"game_id": 1, "period_id": 2, "frame_id": 99, "team_id": 5, "is_ball": False, "x": 30.0},
    ]
    return pd.DataFrame(rows)


def test_frame_slice_selects_exactly_one_game_period_frame():
    got = mod._frame_slice(_frames(), 1, 1, 10)
    assert len(got) == 3
    assert set(got["frame_id"]) == {10}
    assert set(got["period_id"]) == {1}


def test_attacking_team_is_the_non_defending_outfield_team():
    sl = mod._frame_slice(_frames(), 1, 1, 10)
    assert mod._attacking_team_id(sl, defending_team_id=6) == 5
    assert mod._attacking_team_id(sl, defending_team_id=5) == 6


def test_attacking_team_resolution_is_dtype_safe():
    """ADR-019: the frame `team_id` may be nullable Int64 while the provenance carries a plain
    int -- a raw `!=` would silently keep BOTH teams and pick the defender as the attacker."""
    f = _frames()
    f["team_id"] = f["team_id"].astype("Int64")
    sl = mod._frame_slice(f, 1, 1, 10)
    assert mod._attacking_team_id(sl, defending_team_id=6) == 5


def test_attacking_team_is_None_when_only_the_defenders_are_present():
    """Returned rather than guessed: the caller skips the frame instead of scoring a wrong team."""
    only_def = pd.DataFrame([{"game_id": 1, "period_id": 1, "frame_id": 10, "team_id": 6, "is_ball": False, "x": 1.0}])
    assert mod._attacking_team_id(only_def, defending_team_id=6) is None


def test_the_ball_row_is_never_mistaken_for_a_team():
    """The ball carries a null team; including it would make it the 'attacker' on a one-team frame."""
    sl = mod._frame_slice(_frames(), 1, 1, 10)
    assert mod._attacking_team_id(sl, defending_team_id=5) != pytest.approx(float("nan"), nan_ok=True)
    assert mod._attacking_team_id(sl, defending_team_id=5) == 6


def test_threat_arm_is_refused_not_silently_defaulted(monkeypatch, capsys):
    """The threat arm needs a fitted ExpectedThreat and this driver wires NO xT loader: it exposes
    no xT input and never fits one in-process (`ExpectedThreat` gained JSON serialization in
    4.121.0/ADR-100, but loading a chosen fitted model here is a leakage decision for its own cycle),
    and `FrozenXt` wraps an already-fitted in-memory model. Defaulting to `xt=None` would have
    persisted structural zeros -- `compute_threat_pc` returned 0.0 for None before this cycle's guard
    -- and an ICC on a constant column is degenerate while looking like a measurement. So it refuses,
    loudly."""
    import sys

    for arm in ("threat", "both"):
        monkeypatch.setattr(sys, "argv", ["build_gkdv_arm_values.py", "--out", "x", "--arm", arm])
        with pytest.raises(SystemExit) as excinfo:
            mod.main()
        assert "fitted ExpectedThreat" in str(excinfo.value)


@pytest.mark.repo_guard
def test_serialization_exists_and_the_refusal_is_now_a_driver_policy():
    """REVISIT of the old ``test_expected_threat_really_has_no_loader`` pin (its docstring told us to
    revisit rather than leave folklore once serialization was added). ADR-100 (4.121.0) added
    ``ExpectedThreat`` JSON serialization (``to_dict``/``from_dict``/``save``/``load``), so the
    package-wide "no loader exists" fact the threat-arm refusal used to rest on is GONE. The refusal
    is now a DRIVER policy: ``build_gkdv_arm_values`` wires no xT loader and never fits one
    in-process, keeping the threat-arm ICC result unrepresentable HERE. The loud runtime refusal is
    exercised by ``test_threat_arm_is_refused_not_silently_defaulted`` above; this pins the
    relocation so removing the driver policy trips a test rather than sliding in silently."""
    import inspect

    from silly_kicks.xthreat import ExpectedThreat

    # Serialization now exists (ADR-100) -- the old absence pin can no longer hold.
    assert hasattr(ExpectedThreat, "from_dict") and hasattr(ExpectedThreat, "save")
    # The unrepresentability moved to the driver: it declares (and enforces) the no-loader policy.
    assert "driver wires no xT loader" in inspect.getsource(mod)


def test_only_the_DEFENDING_keeper_is_credited():
    """The serving seam writes a row for BOTH teams' keepers, but `build_ghost_frames` substitutes
    only the DEFENDING one. A naive pass-through therefore credits each frame's delta to two
    keepers, one of whom never moved.

    MEASURED on real GS data before this filter existed: 4448 rows from 2224 scored frames, both
    rows per frame carrying an IDENTICAL arm_value under different keeper_keys. That is
    keeper-INDEPENDENT noise, and it compresses between-keeper variance toward zero -- the same
    mechanism that made xT-GK v2 read "keeper-flat" on fabricated origins (ADR-036/PR-S113).
    """
    from silly_kicks.id_compat import ids_equal

    # The two leading DROPPED rows are load-bearing: filtering them leaves a NON-CONTIGUOUS index,
    # which is what real provenance looks like. An all-scored fixture keeps the index at 0..n-1 and
    # hides the mask-alignment crash this reproduces (measured: IndexingError on the real run).
    provenance = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 1, 1, 1],
            "period_id": [1, 1, 1, 1, 1, 1],
            "frame_id": [9, 9, 10, 10, 11, 11],
            "gk_team_id": [5, 6, 5, 6, 5, 6],
            "defending_team_id": [6, 6, 6, 6, 6, 6],
            "player_id": [940, 11241, 940, 11241, 940, 11241],
            "drop_reason": ["ball_row_missing", "ball_row_missing", None, None, None, None],
        }
    )
    # Non-vacuity: BOTH keepers must be present, or the selection has nothing to select from.
    assert provenance["player_id"].nunique() == 2

    scored = provenance[provenance["drop_reason"].isna()].reset_index(drop=True)
    keep = np.asarray(ids_equal(scored["gk_team_id"], scored["defending_team_id"]), dtype=bool)
    selected = scored[keep]

    assert len(selected) == 2, "expected exactly one row per frame"
    assert selected.groupby(["game_id", "period_id", "frame_id"]).size().max() == 1
    assert set(selected["player_id"]) == {11241}, "the ATTACKING team's keeper must not be credited"


def test_defending_keeper_selection_is_dtype_safe():
    """ADR-019: `gk_team_id` and `defending_team_id` may arrive on different dtypes; a raw `==`
    would select NOTHING and silently produce an empty arm-values table."""
    from silly_kicks.id_compat import ids_equal

    scored = pd.DataFrame({"gk_team_id": pd.array([5, 6], dtype="Int64"), "defending_team_id": ["6", "6"]})
    assert int(ids_equal(scored["gk_team_id"], scored["defending_team_id"]).sum()) == 1


def _driver_sources():
    """Every PUBLIC driver in ``scripts/``, DERIVED rather than listed.

    A hand-maintained list rots: a new driver is added, nobody remembers to register it, and the
    gate silently covers one file fewer than it claims. Underscore-prefixed modules are excluded
    because they are imported helpers whose docstrings argparse never prints -- and two of them
    (`_loader_*`) legitimately carry non-ASCII.
    """
    import pathlib

    d = pathlib.Path(__file__).resolve().parents[2] / "scripts"
    return sorted(p for p in d.glob("*.py") if not p.name.startswith("_"))


def _non_ascii(path) -> list[str]:
    return sorted({c for c in path.read_text(encoding="utf-8") if ord(c) > 127})


# PRE-EXISTING debt, pinned EXACTLY (see the both-ways test below), not waved through. Listed
# rather than repaired all at once because a blanket edit of eighteen unrelated drivers is not one
# PR's to make -- but a silent narrowing of the gate to "only the files I happened to touch" would
# have hidden the rest entirely, so the list is exact and shrinks as drivers are touched.
#
# TWO CORRECTIONS, both measured, to what this comment used to assert ("every one of these drivers
# dies with UnicodeEncodeError on `--help` from a cp1252 console"):
#   1. argparse prints the module docstring only when the parser is handed it. Measured across the
#      list: **4 of 18** pass `__doc__` to `ArgumentParser`; the other 14 never print it, so no
#      console encoding can make their `--help` raise.
#   2. NON-ASCII is not NON-cp1252. Measured: an em dash (U+2014) encodes fine in cp1252 and raises
#      on cp437 and ascii; U+0394 raises on all three; U+2265 raises on cp1252 but encodes on cp437.
#      `calibrate_xt_bandwidth` held em dashes ONLY, so it never had the failure on the console the
#      story named -- it was reachable on cp437 or a redirected ascii stdout.
# The gate stays: ASCII-only source is the rule that holds under EVERY console encoding, which is
# the property worth having. Only the justification was wrong, and a gate defended by a claim its
# own population falsifies is one an inconvenienced contributor deletes.
#
# The `calibrate_*` pair also carried a "not modifiable from this cycle" note that is no longer
# true: the owner ruled (2026-07-29) that the corpus-driver cycle has NO isolation exclusions, and
# `calibrate_xt_bandwidth` was cleaned when that cycle migrated it. `calibrate_tracking_defaults`
# follows when its own migration lands.
# EMPTIED IN PR 5 (TODO L35 closed). All 16 pinned drivers are now ASCII-only. The debt was
# 62 characters across 5 distinct code points -- 43 em dashes, 15 section signs, 2 arrows, one
# U+0394 and one U+00F7 -- substituted `--` / `S` / `->` / `delta` / `/`. The feared readability
# cost of de-mathing comments did not materialise: exactly two of the 62 were maths symbols.
#
# Keep this frozenset EMPTY. `test_the_known_offender_list_is_EXACT` fails in both directions, so
# a new offender cannot join silently -- but an empty list is only self-maintaining while nobody
# re-adds an entry instead of fixing the file. Fix the file.
_KNOWN_NON_ASCII_DRIVERS: frozenset[str] = frozenset()


@pytest.mark.repo_guard
@pytest.mark.parametrize("src", _driver_sources(), ids=lambda p: p.stem)
def test_driver_source_is_ascii_so_help_works_on_windows(src):
    """A driver whose `--help` prints its module docstring dies with UnicodeEncodeError the moment
    that docstring holds a character the console cannot encode -- measured: U+0394 in a delta
    description, on cp1252.

    ASCII-only is the rule rather than cp1252-safe because which characters survive depends on the
    console: an em dash encodes on cp1252 and raises on cp437, U+2265 does the opposite (both
    measured; see `_KNOWN_NON_ASCII_DRIVERS`). ASCII is the only set that holds under all of them,
    and it needs no per-file reasoning about which parser prints what."""
    if src.stem in _KNOWN_NON_ASCII_DRIVERS:
        pytest.skip("pre-existing debt, pinned exactly by test_the_known_offender_list_is_EXACT")
    assert not _non_ascii(src), f"non-ASCII in {src.name} can break --help on a non-UTF-8 console: {_non_ascii(src)}"


@pytest.mark.repo_guard
def test_the_known_offender_list_is_EXACT():
    """Fails in BOTH directions, which is the only thing that stops a debt list from becoming a
    dumping ground: a NEW offender cannot join silently, and a FIXED one must be removed from the
    list. A one-sided `actual <= known` would let the gate rot into permanent permission."""
    actual = {p.stem for p in _driver_sources() if _non_ascii(p)}
    assert actual == set(_KNOWN_NON_ASCII_DRIVERS), (
        f"new offenders: {sorted(actual - _KNOWN_NON_ASCII_DRIVERS)}; "
        f"fixed, remove from the list: {sorted(_KNOWN_NON_ASCII_DRIVERS - actual)}"
    )


@pytest.mark.repo_guard
def test_the_ascii_gate_actually_covers_the_drivers_it_claims_to():
    """Meta-assertion: a derived list that silently resolved to nothing would make every
    parametrised case above vacuous -- and the drivers THIS cycle ships must be actively checked,
    never skipped as debt."""
    names = {p.stem for p in _driver_sources()}
    mine = {"build_gkdv_arm_values", "build_layer2_spells", "run_signoff_power"}
    assert mine <= names
    assert not (mine & _KNOWN_NON_ASCII_DRIVERS), "this cycle's own drivers must not be on the debt list"
    assert not any(n.startswith("_") for n in names)


def test_corpus_manifest_AGGREGATES_every_partition(tmp_path):
    """MEASURED defect this replaces: with 8 parallel workers all writing one shared
    `arm_values_manifest.json`, the last writer won -- `totals` described a SINGLE partition
    (n_matches: 8) while `arms_written` covered all 64. The data was never wrong; the artifact
    misdescribed its own SCOPE, which for a provenance-bearing file is the same class of defect as
    a false commit SHA.

    `drop_reasons` cannot be recomputed from the shard table (it holds only SCORED rows), so
    aggregation must read the per-worker manifests.
    """
    import json

    for i in range(3):
        (tmp_path / f"manifest_p{i}.json").write_text(
            json.dumps(
                {
                    "n_frames_in": 100,
                    "n_frames_scored": 10,
                    "n_matches": 8,
                    "drop_reasons": {"no_possession": 60, "ball_far_from_attacked_goal": 30},
                    "partition": f"p{i}",
                }
            ),
            encoding="utf-8",
        )

    got = mod._aggregate_manifests(tmp_path)
    assert got["n_matches"] == 24, "must SUM partitions, not report the last writer's 8"
    assert got["n_frames_in"] == 300
    assert got["n_frames_scored"] == 30
    assert got["drop_reasons"] == {"no_possession": 180, "ball_far_from_attacked_goal": 90}
    assert got["n_partitions"] == 3
    assert got["partitions"] == ["p0", "p1", "p2"]
    assert got["conservation_holds"] is True


def test_conservation_is_reported_FALSE_when_it_genuinely_fails(tmp_path):
    """The other side. A conservation flag that only ever reads True is decoration -- it must be
    able to say no, or a run that lost frames would look healthy."""
    import json

    (tmp_path / "manifest_p0.json").write_text(
        json.dumps({"n_frames_in": 100, "n_frames_scored": 10, "n_matches": 1, "drop_reasons": {"x": 5}}),
        encoding="utf-8",
    )
    got = mod._aggregate_manifests(tmp_path)
    assert got["conservation_holds"] is False, "10 + 5 != 100 must be reported as a failure"


def test_aggregate_of_an_empty_dir_is_empty_not_a_crash(tmp_path):
    got = mod._aggregate_manifests(tmp_path)
    assert got["n_partitions"] == 0
    assert got["n_matches"] == 0


def _install_gkdv_corpus(monkeypatch, keys):
    """The real `main()` control flow over a fake corpus; the per-frame science is stubbed to a report
    of 10 frames all dropped for `no_possession` (counts are the point here, not arm values)."""
    import types

    from _fake_corpus import SpyLoader, install_fake_corpus, make_loaded, make_ref

    import scripts._loader_pining as loader
    import silly_kicks.gkdv as gkdv
    import silly_kicks.tracking as trk

    frames = pd.DataFrame({"game_id": [1], "period_id": [1], "frame_id": [1]})
    refs = [make_ref(p, m) for p, m in keys]
    served = {(p, m): make_loaded(p, m, frames=frames, home_team_id=5) for p, m in keys}
    install_fake_corpus(monkeypatch, loader, refs=refs, loader=SpyLoader(served))
    report = types.SimpleNamespace(n_frames_in=10, n_frames_scored=0, drop_reasons={"no_possession": 10})
    provenance = pd.DataFrame(
        {
            "drop_reason": ["no_possession"],
            "gk_team_id": [5],
            "defending_team_id": [5],
            "game_id": [1],
            "period_id": [1],
            "frame_id": [1],
            "player_id": [9],
            "gk_reads_estimate": pd.array([pd.NA], dtype="boolean"),
        }
    )
    monkeypatch.setattr(trk, "infer_ball_carrier", lambda f: None)
    monkeypatch.setattr(trk, "derive_team_in_possession", lambda f, c: f)
    monkeypatch.setattr(trk, "resolve_defended_goals", lambda f: None)
    monkeypatch.setattr(gkdv, "build_ghost_frames", lambda f, **k: (f, provenance, report))


def _gkdv_run(monkeypatch, tmp_path, out, keys, *extra):
    import json
    import sys

    _install_gkdv_corpus(monkeypatch, keys)
    name = f"{extra[0] if extra else 'w'}_{'_'.join(m for _p, m in keys)}"
    slice_json = tmp_path / f"{name}.json"
    ids: dict = {}
    for p, m in keys:
        ids.setdefault(p, []).append(m)
    slice_json.write_text(json.dumps(ids), encoding="utf-8")
    argv = ["build_gkdv_arm_values.py", "--out", str(out), "--match-ids-json", str(slice_json), "--allow-dirty"]
    monkeypatch.setattr(sys, "argv", argv + [a for a in extra if a.startswith("--")])
    mod.main()
    return slice_json.stem


_GS = (("gradientsports", "m1"), ("gradientsports", "m2"))


def test_a_worker_manifest_records_the_keys_it_covered(tmp_path, monkeypatch):
    import json

    out = tmp_path / "out"
    tag = _gkdv_run(monkeypatch, tmp_path, out, _GS[:1])
    assert json.loads((out / f"manifest_{tag}.json").read_text(encoding="utf-8"))["partition_keys"] == [
        "gradientsports__m1"
    ]


def test_reduce_only_after_two_workers_counts_each_match_ONCE(tmp_path, monkeypatch):
    """MEASURED (combined-cycle Phase B): two 32-match workers plus a counting full-population pass
    reported `n_matches: 128` and doubled frame counts. --reduce-only counts each match once."""
    import json

    out = tmp_path / "out"
    _gkdv_run(monkeypatch, tmp_path, out, _GS[:1])
    _gkdv_run(monkeypatch, tmp_path, out, _GS[1:])
    tag = _gkdv_run(monkeypatch, tmp_path, out, _GS, "pop", "--reduce-only")
    assert not (out / f"manifest_{tag}.json").exists(), "a reduce writes no per-worker manifest"
    corpus = json.loads((out / "arm_values_manifest.json").read_text(encoding="utf-8"))
    assert corpus["n_matches"] == 2 and corpus["n_frames_in"] == 20
    assert corpus["drop_reasons"] == {"no_possession": 20}
    assert corpus["conservation_holds"] is True
    assert corpus["reduce_mode"] == "driver-reduce-only" and corpus["population_size"] == 2
    assert corpus["commit_consistent"] is True and "partition_keys" not in corpus


def test_reduce_only_refuses_an_incomplete_population(tmp_path, monkeypatch):
    out = tmp_path / "out"
    _gkdv_run(monkeypatch, tmp_path, out, _GS[:1])
    with pytest.raises(SystemExit, match="1 of 2 population matches have no shard"):
        _gkdv_run(monkeypatch, tmp_path, out, _GS, "pop", "--reduce-only")


def test_reduce_only_needs_the_population(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["build_gkdv_arm_values.py", "--out", str(tmp_path), "--reduce-only"])
    with pytest.raises(SystemExit):
        mod.main()
    assert "--reduce-only needs --match-ids-json" in capsys.readouterr().err


def test_a_COUNTING_pass_over_finished_partitions_is_refused(tmp_path, monkeypatch):
    """The measured double count, reproduced end to end: refused, not reported as twice the corpus."""
    out = tmp_path / "out"
    _gkdv_run(monkeypatch, tmp_path, out, _GS[:1])
    _gkdv_run(monkeypatch, tmp_path, out, _GS[1:])
    with pytest.raises(ValueError, match="overlap"):
        _gkdv_run(monkeypatch, tmp_path, out, _GS, "pop")


def test_a_frame_with_an_estimated_keeper_has_no_row_and_a_named_reason():
    """Four rows of the defending keeper: seen, estimated, seen, and a keeper of a provider with no flag."""
    import types

    scored = pd.DataFrame(
        {"frame_id": [1, 2, 3, 4], "gk_reads_estimate": pd.array([False, True, False, False], dtype="boolean")}
    )
    report = types.SimpleNamespace(n_frames_in=10, n_frames_scored=4, drop_reasons={"no_possession": 6})
    kept, counts = mod._seen_keepers(scored, report)
    assert kept["frame_id"].tolist() == [1, 3, 4]
    assert counts.pop("drop_reasons") == {"no_possession": 6, "keeper_estimated": 1}
    assert counts == {"n_frames_in": 10, "n_frames_scored": 3, "n_matches": 1}
    counts["drop_reasons"] = {"no_possession": 6, "keeper_estimated": 1}
    assert mod._with_conservation(dict(counts))["conservation_holds"] is True
    assert report.drop_reasons == {"no_possession": 6}  # the report of the engine stays as it is
    kept, counts = mod._seen_keepers(kept, report)
    assert len(kept) == 3 and counts["n_frames_scored"] == 4 and "keeper_estimated" not in counts["drop_reasons"]
