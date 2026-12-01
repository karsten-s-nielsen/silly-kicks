"""Unit tests for the SB360 real-data coverage driver.

No ``__init__.py`` in this directory -- it would shadow the ``scripts`` namespace package.
Everything here runs offline; the network-gated smoke is marked ``e2e``.
"""

from __future__ import annotations

import ast
import inspect
import math

import pytest

import scripts.build_sb360_coverage as mod
from tests.scripts._stage_harness import stage_declares


def test_competition_ids_are_resolved_and_name_asserted():
    """Prose verification does not survive an upstream renumber."""
    catalogue = [
        {
            "competition_id": 44,
            "season_id": 107,
            "competition_name": "Major League Soccer",
            "season_name": "2023",
            "competition_gender": "male",
        }
    ]
    got = mod.resolve_competition(44, 107, catalogue=catalogue, expect_name="Major League Soccer")
    assert got["competition_gender"] == "male"

    with pytest.raises(mod.CompetitionMismatchError, match=r"expected"):
        mod.resolve_competition(44, 107, catalogue=catalogue, expect_name="Bundesliga")


def test_missing_competition_raises_rather_than_sampling_silently():
    with pytest.raises(mod.CompetitionMismatchError, match=r"not found"):
        mod.resolve_competition(999, 1, catalogue=[], expect_name="x")


def test_observed_pitch_fraction_is_normalised_by_the_STATSBOMB_pitch():
    """`visible_area` arrives in StatsBomb's 120x80 frame, NOT SPADL's 105x68.

    Dividing by 105*68 gives ~1.34 for a fully-visible frame -- a "fraction" above 1, reported
    to a club.
    """
    full = [0.0, 0.0, 120.0, 0.0, 120.0, 80.0, 0.0, 80.0]
    assert mod.observed_pitch_fraction(full) == pytest.approx(1.0)

    half = [0.0, 0.0, 60.0, 0.0, 60.0, 80.0, 0.0, 80.0]
    assert mod.observed_pitch_fraction(half) == pytest.approx(0.5)

    # ADR-055: NaN, not 0.0. "Nothing was published" and "the camera saw none of the pitch"
    # are different findings, and averaging the second in for every event lacking a 360 record
    # is what the n_with_polygon denominator now prevents.
    assert math.isnan(mod.observed_pitch_fraction([]))
    assert math.isnan(mod.observed_pitch_fraction([1.0, 2.0]))
    # An ODD-length flat list is malformed provider data. It must report unusable, not crash:
    # this function runs per-event across a corpus, so a raise would kill a multi-hour pass.
    # (The retired `visible_fraction` raised IndexError here.)
    assert math.isnan(mod.observed_pitch_fraction([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))


def test_defending_keeper_is_keeper_AND_NOT_teammate():
    """`keeper` alone answers 'a keeper is visible', which is a different question.

    Freeze-frame flags are relative to the ACTOR, so the DEFENDING keeper -- the one the spec
    asks about -- is the keeper who is not a teammate.
    """
    players = [
        {"keeper": True, "teammate": True},  # the attacking side's own keeper
        {"keeper": False, "teammate": False},
        {"keeper": False, "teammate": True},
    ]
    assert mod.defending_gk_visible(players) is False

    players.append({"keeper": True, "teammate": False})
    assert mod.defending_gk_visible(players) is True


def test_acting_side_keeper_is_the_relevant_one_for_distribution_and_saves():
    """WHICH keeper matters depends on the action, and using only one reads 0% by construction.

    On a goal kick or a save the keeper IS the actor, so `keeper AND NOT teammate` excludes them
    however good the coverage is. Measured on MLS 2023 match 3877060 before the fix: `goalkick`
    and `keeper_save` both read exactly 0.000 -- which would have told a club its goal-kick
    coverage was nil. After: both read 1.000 on the acting-side rate.
    """
    acting_keeper = [{"keeper": True, "teammate": True}, {"keeper": False, "teammate": False}]
    assert mod.acting_side_gk_visible(acting_keeper) is True
    assert mod.defending_gk_visible(acting_keeper) is False, (
        "the defending rate MUST be False here -- that is the definitional artefact this pair "
        "of metrics exists to separate, not a bug to paper over"
    )

    opposing_keeper = [{"keeper": True, "teammate": False}]
    assert mod.defending_gk_visible(opposing_keeper) is True
    assert mod.acting_side_gk_visible(opposing_keeper) is False


def test_gk_domain_types_are_SPADL_names_not_statsbomb_ones():
    """The constant is matched against REAL SPADL actions from the converter.

    StatsBomb has no `Cross` type (it is `pass_cross == True`), no `Goal Kick` type (it is
    `pass_type == "Goal Kick"`), and its keeper type is `"Goal Keeper"`. Matching SPADL names
    against StatsBomb's taxonomy would silently reduce `is_gk_domain` to "pass or shot".
    """
    import silly_kicks.spadl as spadl

    valid = set(spadl.actiontypes_df()["type_name"])
    unknown = set(mod.GK_DOMAIN_TYPES) - valid
    assert not unknown, f"GK_DOMAIN_TYPES contains non-SPADL names: {sorted(unknown)}"
    assert "goalkick" in mod.GK_DOMAIN_TYPES, "goal kicks are the spec's named GK-domain event"


def test_partition_naming_no_ids_for_a_cell_drops_it():
    """An empty list and an absent key are BOTH falsy; conflating them makes a worker load the
    entire unsliced manifest (ADR-052's measured defect)."""
    assert mod._ids_for_cell({"44:107": []}, 44, 107) == (True, None)
    assert mod._ids_for_cell({"44:107": [1, 2]}, 44, 107) == (False, [1, 2])
    assert mod._ids_for_cell({"72:107": [1]}, 44, 107) == (True, None)
    # Unpartitioned caller: do NOT drop, take the default slice.
    assert mod._ids_for_cell(None, 44, 107) == (False, None)


def test_driver_never_shells_out_to_rev_parse():
    """Matched on CALLS, so prose describing the defect is not mistaken for committing it."""
    tree = ast.parse(inspect.getsource(mod))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            flat = ast.dump(node)
            assert "rev-parse" not in flat, "driver shells out to git rev-parse"


def test_statsbombpy_is_imported_lazily():
    """`--help` and these unit tests must not need the optional dependency."""
    tree = ast.parse(inspect.getsource(mod))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.col_offset == 0:
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            # Match the PACKAGE, not the substring. `silly_kicks.providers.statsbomb` is the
            # in-repo parse port -- a first-party module with no optional dependency behind it --
            # and a "statsbomb" substring test flags it the moment it exists. Only `statsbombpy`
            # is the optional dep that `--help` must not require.
            roots = {n.split(".")[0] for n in names if n}
            assert "statsbombpy" not in roots, "statsbombpy is imported at module level; --help would require it"


@pytest.mark.e2e
def test_measure_match_against_real_open_360():
    """Deselected from the normal suite: network + slow. Self-skips without statsbombpy."""
    pytest.importorskip("statsbombpy")
    import scripts._sb_open_data as sbod

    sbod.assert_statsbomb_open_data_mode()
    catalogue = sbod._open_competitions(None)
    row = mod.resolve_competition(44, 107, catalogue=catalogue, expect_name="Major League Soccer")
    assert row["competition_gender"] == "male"

    from scripts._sb_open_data import OpenDataRef, fetch_open_360_raw

    matches = sbod._open_matches(44, 107, None)
    match_id = sorted(matches)[0]
    home = matches[match_id]["home_team"]
    home_id = home.get("home_team_id", home.get("id")) if isinstance(home, dict) else home
    assert home_id is not None  # the SB manifest always carries a home team; narrows None for int()

    ref = OpenDataRef(44, 107, str(match_id), int(home_id))
    events, frames_raw = fetch_open_360_raw(ref.match_id)
    out = mod.measure_match((ref, events, frames_raw))
    assert len(out) > 0, "no freeze-frames returned -- 360 may be absent for this match"
    assert {
        "n_events",
        "n_defending_gk_visible",
        "defending_gk_visible_rate",
        "n_acting_side_gk_visible",
        "acting_side_gk_visible_rate",
    } <= set(out.columns)

    # BOTH keeper rates must be live, or one of them is a column of zeros nobody notices.
    gk = out[out["is_gk_domain"]]
    assert gk["defending_gk_visible_rate"].max() > 0.0, "no defending keeper seen on any GK action"
    assert gk["acting_side_gk_visible_rate"].max() > 0.0, "no acting-side keeper seen either"
    # ADR-042: the mean rests on n_with_polygon, and is NaN -- never 0.0 -- where nothing was
    # published. Assert on the supported subset, and assert the denominator agrees, or a
    # bucket that lost every polygon would read as a clean pass over an empty mean.
    supported = out["mean_observed_pitch_fraction"].notna()
    assert supported.any(), "no bucket carried a visible_area polygon at all"
    assert out.loc[supported, "mean_observed_pitch_fraction"].between(0.0, 1.0).all()
    assert (out.loc[supported, "n_with_polygon"] > 0).all()
    assert (out.loc[~supported, "n_with_polygon"] == 0).all()

    types = set(out["action_type"])
    assert types != {"unmapped"}, "event_uuid -> SPADL type join resolved nothing"
    assert "pass" in types, f"no SPADL passes -- converter output looks wrong: {sorted(types)}"
    # NON-VACUOUS GK check: `is_gk_domain.any()` passes on any match with a shot. `goalkick`
    # can ONLY appear if the converter ran, since StatsBomb encodes it as a pass sub-type.
    assert "goalkick" in types, f"no SPADL goalkick -- converter did not run: {sorted(types)}"


# The shard SCHEMA and the generation TOKEN must move together. `for_each` fingerprints
# `token_inputs` only -- never the source -- so a column change with a stale token resolves to
# the same generation directory, skips every existing shard as already-done, and combines the
# PREVIOUS schema while reporting a clean, conserved pass. Measured live: 22 shards carrying
# `mean_visible_pitch_fraction` survived the ADR-042 denominator fix, and would have been
# served in its place. Nothing in the suite could see it -- the driver's own e2e assertion on
# the renamed column is `e2e`, which CI does not run.
_PINNED_SCHEMA = (
    "sb360-coverage-3",
    (
        "competition_id",
        "season_id",
        "match_id",
        "action_type",
        "n_events",
        "n_defending_gk_visible",
        "defending_gk_visible_rate",
        "n_acting_side_gk_visible",
        "acting_side_gk_visible_rate",
        "mean_players_visible",
        "n_with_polygon",
        "mean_observed_pitch_fraction",
        "n_actions",
        "n_actions_with_frame",
        "frame_existence_rate",
        "is_gk_domain",
        "match_join_rate",
    ),
)


def test_shard_schema_and_generation_token_move_together():
    """A column change with an un-bumped token silently serves the previous generation."""
    token, columns = _PINNED_SCHEMA
    assert mod._EMITTED_SHARD_COLUMNS == columns, (
        "measure_match's emitted columns changed. Bump _SHARD_SCHEMA_VERSION AND update "
        "_PINNED_SCHEMA here, or the next run reuses the old generation's shards and reports "
        "success while combining the old schema."
    )
    assert mod._SHARD_SCHEMA_VERSION == token, (
        "the shard schema token changed without _PINNED_SCHEMA being updated -- update both, "
        "so the pair stays the thing under review."
    )


def test_emitted_columns_are_what_measure_match_actually_builds():
    """Non-vacuity: the declaration must track the real dict, not a stale copy of it."""
    tree = ast.parse(inspect.getsource(mod.measure_match).lstrip())
    # The row dict is the only one whose keys are all string constants and which carries the
    # join-rate key; find it structurally rather than by position.
    built = [
        tuple(k.value for k in node.keys if isinstance(k, ast.Constant))
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        and any(isinstance(k, ast.Constant) and k.value == "match_join_rate" for k in node.keys)
    ]
    assert len(built) == 1, f"expected exactly one shard-row dict, found {len(built)}"
    assert built[0] == mod._EMITTED_SHARD_COLUMNS, (
        "_EMITTED_SHARD_COLUMNS disagrees with the dict measure_match actually builds: "
        f"declared={mod._EMITTED_SHARD_COLUMNS} built={built[0]}"
    )


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) ---------------------------------------------------------------

MODULE = "scripts.build_sb360_coverage"


def _run(tmp_path, monkeypatch, *args):
    pytest.importorskip("statsbombpy")  # the open-data pin needs it (the hfjobs group: CI goldens job, HF)
    import json

    from scripts._toy_corpora import TOY_PARAMS, toy_session
    from tests._statsbombpy_guard import preserved_open_data_paths
    from tests.scripts._stage_harness import export, run_in_process

    argv = list(args) or list(TOY_PARAMS[MODULE])
    with preserved_open_data_paths(), toy_session(MODULE, tmp_path / "data") as (data, env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        ctx = run_in_process(mod.PIPELINE, argv, store=tmp_path / "store", data_root=data)
        out = export(ctx, tmp_path / "out")
    return out, json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def test_the_pipeline_writes_the_coverage_rows_and_the_manifest(tmp_path, monkeypatch):
    """End to end on the toy (the committed WWC2023 360 slice served as open data, twice): one row per
    (match, SPADL action type), the declared columns, both matches; the manifest counts and stamps the run."""
    import pandas as pd

    out, manifest = _run(tmp_path, monkeypatch)
    assert sorted(f.name for f in out.iterdir()) == ["coverage.parquet", "manifest.json"]
    rows = pd.read_parquet(out / "coverage.parquet")
    assert tuple(rows.columns) == mod._EMITTED_SHARD_COLUMNS
    assert sorted(set(rows["match_id"])) == [3893795, 3893799] and set(rows["competition_id"]) == {72}
    assert rows["n_events"].sum() > 0 and rows["n_with_polygon"].sum() > 0  # the frames were read
    assert (manifest["n_attempted"], manifest["n_failed"]) == (2, 0)
    assert manifest["competitions"] == ["72:107"] and manifest["schema"] == mod._SHARD_SCHEMA_VERSION
    assert manifest["run_commit"] and isinstance(manifest["run_tree_dirty"], bool)


def test_a_failed_match_is_counted_and_the_rest_are_measured(tmp_path, monkeypatch):
    """As the legacy `for_each` pass did: a match that fails is recorded (``n_failed``), the others still measure."""
    import pandas as pd

    real = mod.measure_match

    def flaky(item):
        if item[0].match_id == "3893799":
            raise ValueError("planted failure")
        return real(item)

    monkeypatch.setattr(mod, "measure_match", flaky)
    out, manifest = _run(tmp_path, monkeypatch)
    assert (manifest["n_attempted"], manifest["n_failed"]) == (2, 1)
    assert set(pd.read_parquet(out / "coverage.parquet")["match_id"]) == {3893795}


def test_a_competition_that_resolves_to_another_name_stops_the_listing(tmp_path, monkeypatch):
    """The name guard holds in the pipeline: a cell whose id names another competition refuses before sampling."""
    from tests.scripts._stage_harness import StageIncompleteError

    monkeypatch.setitem(mod.EXPECTED_NAMES, (72, 107), "Not The Women's World Cup")
    with pytest.raises(StageIncompleteError, match="refs"):
        _run(tmp_path, monkeypatch)


def test_the_schema_token_is_what_the_matches_stage_declares(monkeypatch):
    """Pinning the constant proves nothing if the stage declares another literal: it reads the constant."""
    stage = next(s for s in mod.PIPELINE.stages if s.name == "matches")
    monkeypatch.setattr(mod, "_SHARD_SCHEMA_VERSION", "sb360-coverage-probe")
    assert stage_declares(stage, {})["schema"] == "sb360-coverage-probe"


def test_the_listing_takes_the_first_ids_per_cell_unless_a_partition_names_them():
    """`--matches-per-cell` caps a cell at its lowest ids; a partition's ids win; a partition naming none drops it."""
    manifests = {(72, 107): {5: {"home_team": {"home_team_id": 1}}, 3: {"home_team": {"home_team_id": 2}},
                             9: {"home_team": {"home_team_id": 3}}}}  # fmt: skip
    cells = [{"competition_id": 72, "season_id": 107}]

    def ids(**kw):
        refs = mod._list_match_refs(cells, manifest=lambda c, s: manifests[(c, s)], **kw)
        return [(r.match_id, r.home_team_id) for r in refs]

    assert ids(override=None, matches_per_cell=2) == [("3", 2), ("5", 1)]
    assert ids(override={"72:107": [9]}, matches_per_cell=2) == [("9", 3)]
    assert ids(override={"44:107": [9]}, matches_per_cell=2) == []
