"""The pining loader's EVENTS-ONLY path (TF-56 Commit-2 driver xT-fit scaling fix).

xT is event-only: ``ExpectedThreat.fit`` reads SPADL actions and never tracking. The TF-56 driver used
to obtain its fit corpus via ``list(load_matches(..., tracking_limit=0))``, which (a) still DOWNLOADED
and PARSED every match's tracking (``tracking_limit`` caps frames only AFTER the parse; measured
~44 s/match, ~12 h over the 980-match owner corpus) and (b) materialized every match's frames at once
(the DGX fit process died of OOM with no traceback). ``events_only=True`` never requests the tracking
artifact and never builds frames, so the full corpus streams in minutes with bounded memory.

The load-bearing property is BYTE-IDENTITY of the actions: an events-only build must produce exactly
the actions the full build produces, or the xT surface would silently depend on which path fit it.
Each builder is proven against its full path on committed/real-shaped fixtures -- with the tracking
artifact ABSENT from ``paths``, so any read of it would raise rather than pass unnoticed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

import scripts._loader_pining as lp
from scripts._typed_store import typed_tables
from silly_kicks.bridge import to_frames
from silly_kicks.ingest.dfl import DflFileError
from silly_kicks.tracking._action_time import sync_action_times
from tests._typed_matches import dfl_events_with_final_whistle

_DATASETS = Path(__file__).resolve().parents[1] / "datasets"
_IDSSE = _DATASETS / "sportec" / "idsse_slice"
_SC = _DATASETS / "skillcorner"
_GS = _DATASETS / "gradientsports" / "delivered" / "gradientsports_99998_"
_SB360 = _DATASETS / "statsbomb" / "three-sixty"  # WWC2023 golden slice (events.json + frames.json)
_SB360_MATCH_ID = 3893795

_SC_ARTIFACTS = {
    "a": "1886347_dynamic_events.csv",
    "b": "1886347_match.json",
    "c": "1886347_tracking_extrapolated.jsonl",
}


# --------------------------------------------------------------------------------------------------
# _artifact_roles: which artifacts a build downloads
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "artifacts"),
    [("idsse", {}), ("gradientsports", {}), ("skillcorner", _SC_ARTIFACTS)],
)
def test_artifact_roles_request_tracking_only_on_the_full_path(provider, artifacts):
    full = lp._artifact_roles(provider, artifacts)
    events_only = lp._artifact_roles(provider, artifacts, events_only=True)
    assert "tracking" in full
    assert "tracking" not in events_only  # the whole point: the tracking file is never downloaded
    assert {"events", "metadata"} <= set(events_only)
    assert set(events_only) == set(full) - {"tracking"}  # nothing else is dropped


def test_artifact_roles_skillcorner_events_only_does_not_need_a_tracking_artifact():
    # Resolving the tracking key raises KeyError when the manifest lists none; events-only must not ask.
    no_tracking = {k: v for k, v in _SC_ARTIFACTS.items() if "tracking" not in v}
    with pytest.raises(KeyError):
        lp._artifact_roles("skillcorner", no_tracking)
    roles = lp._artifact_roles("skillcorner", no_tracking, events_only=True)
    assert roles == {"events": "a", "metadata": "b"}


def test_artifact_roles_statsbomb_events_only_drops_freeze_frames(monkeypatch):
    # INVERTED (CDLS-SPEC-03, ratified 2026-09-23): freeze_frames IS the tracking-side artifact and the
    # actions never read it, so an events-only StatsBomb load drops it exactly as the tracking providers
    # drop `tracking`. It is not a caller error.
    full = lp._artifact_roles("statsbomb", {})
    events_only = lp._artifact_roles("statsbomb", {}, events_only=True)
    assert "freeze_frames" in full
    assert "freeze_frames" not in events_only
    assert set(events_only) == set(full) - {"freeze_frames"} == {"events", "metadata", "roster"}


def test_artifact_roles_unknown_provider_raises():
    with pytest.raises(ValueError, match="unknown pining provider"):
        lp._artifact_roles("nope", {})


# --------------------------------------------------------------------------------------------------
# Per-provider byte-identity: the events-only build (_build_match_actions) == the full build's actions,
# with the tracking artifact ABSENT from paths (any tracking read raises KeyError). DFL: the full build's actions
# before the time step, and the step on them gives the full build (ADR-147)
# --------------------------------------------------------------------------------------------------


def _assert_the_full_build_is_the_step_on(actions: pd.DataFrame, full_paths, full_actions: pd.DataFrame) -> None:
    """``actions`` are the actions of the full read before the time step, and the step on them, with the frames of the
    whole match, gives ``full_actions`` (ADR-147). Both comparisons are exact on the whole table."""
    tables = typed_tables("idsse", full_paths, store=None)
    before, _home = lp._idsse_actions(tables)
    pd.testing.assert_frame_equal(actions, before, check_exact=True)
    pd.testing.assert_frame_equal(sync_action_times(actions, to_frames(tables)), full_actions, check_exact=True)
    assert full_actions["time_source"].eq("elastic").any()  # non-vacuity: the step moved rows


def test_idsse_events_only_actions_are_the_full_build_before_the_time_step(tmp_path):
    full_paths = {
        "metadata": _IDSSE / "info.xml",
        "events": dfl_events_with_final_whistle(tmp_path, 2700.5),  # without positions a period ends at its whistle
        "tracking": _IDSSE / "positions.xml",
    }
    events_paths = {k: v for k, v in full_paths.items() if k != "tracking"}
    full_actions, full_frames, full_home = lp._build_idsse(full_paths, None)
    actions, home = lp._build_match_actions("idsse", "DFL-MAT-J03WMX", events_paths)
    assert home == full_home
    assert len(full_frames) > 0  # non-vacuity: the full build really did build frames
    _assert_the_full_build_is_the_step_on(actions, full_paths, full_actions)


def _gs_match(tmp: Path, *, et_flag) -> dict[str, Path]:
    """The committed made GS match (periods 1-4, i.e. WITH extra time), its metadata with this extra-time flag."""
    paths = {role: Path(f"{_GS}{role}.json") for role in ("metadata", "roster", "events")}
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    meta[0]["homeTeamStartLeftExtraTime"] = et_flag
    paths["metadata"] = tmp / "metadata.json"
    paths["metadata"].write_text(json.dumps(meta), encoding="utf-8")
    return {**paths, "tracking": Path(f"{_GS}tracking.jsonl.bz2")}


@pytest.mark.parametrize("et_flag", [True, False], ids=["et-left", "et-right"])
def test_gradientsports_events_only_actions_are_byte_identical_to_the_full_build(tmp_path, et_flag):
    """Both paths read the extra-time direction of the metadata, through the bridge (ADR-146)."""
    full_paths = _gs_match(tmp_path, et_flag=et_flag)
    events_paths = {k: v for k, v in full_paths.items() if k != "tracking"}
    full_actions, full_frames, full_home = lp._build_gradientsports(full_paths, None)
    actions, home = lp._build_match_actions("gradientsports", "99998", events_paths)
    assert home == full_home
    assert len(full_frames) > 0  # non-vacuity: the full build really did build frames
    pd.testing.assert_frame_equal(actions, full_actions)
    assert set(full_actions["period_id"].unique()) == set(full_frames["period_id"].unique()) == {1, 2, 3, 4}


def test_the_dfl_full_build_reads_a_match_with_positions_and_no_final_whistle():
    """The full build reads the typed tables once, with the positions file: each period ends at its last frame.

    The committed slice has no ``FinalWhistle``. The events-only load reads the events alone, where a period ends at
    its ``FinalWhistle``, so it refuses the same events by name.
    """
    full_paths = {role: _IDSSE / name for role, name in (("metadata", "info.xml"), ("events", "events.xml"))}
    full_paths["tracking"] = _IDSSE / "positions.xml"
    actions, frames, _home = lp._build_idsse(full_paths, None)
    assert len(actions) > 5 and len(frames) > 0
    events_paths = {role: path for role, path in full_paths.items() if role != "tracking"}
    with pytest.raises(DflFileError, match="FinalWhistle: has no event"):
        lp._build_match_actions("idsse", "DFL-MAT-J03WMX", events_paths)


def test_a_gradientsports_match_with_extra_time_and_no_direction_is_refused(tmp_path):
    """The converter refuses the events of extra time with no direction (ADR-010); no path drops them."""
    full_paths = _gs_match(tmp_path, et_flag=None)
    events_paths = {k: v for k, v in full_paths.items() if k != "tracking"}
    with pytest.raises(ValueError, match="home_team_start_left_extratime"):
        lp._build_gradientsports(full_paths, None)
    with pytest.raises(ValueError, match="home_team_start_left_extratime"):
        lp._build_match_actions("gradientsports", "99998", events_paths)


def test_gradientsports_loader_frames_are_period_relative(tmp_path):
    """ADR-017 / ADR-133: GS frames take periodElapsedTime (period-relative), the clock the GS actions
    use. periodGameClockTime is the match clock (period 2 starts at 2700 s) and must not reach the frames."""
    from silly_kicks.tracking.utils import validate_time_base

    full_paths = _gs_match(tmp_path, et_flag=False)
    actions, frames, _home = lp._build_gradientsports(full_paths, None)
    starts = frames.groupby("period_id")["time_seconds"].min()
    assert set(starts.index) >= {1, 2}  # non-vacuity: two periods of tracking
    assert (starts < 60.0).all(), starts  # each period's clock restarts; the match clock would start P2 at 2700 s
    validate_time_base(actions, frames, on_mismatch="raise")


# --------------------------------------------------------------------------------------------------
# Thread-through: load_matches -> _build_match_with_retry -> _download_artifacts + _build_match_actions
# --------------------------------------------------------------------------------------------------


def test_statsbomb_events_only_actions_are_byte_identical_to_the_full_build():
    # INVERTED (CDLS-SPEC-03): StatsBomb events-only actions == the full build's actions, with the
    # freeze_frames artifact ABSENT from paths (any read of it would KeyError, not pass unnoticed).
    events_paths = {"events": _SB360 / "events.json", "metadata": _SB360 / "metadata.json"}
    full_paths = {**events_paths, "freeze_frames": _SB360 / "frames.json"}
    full_actions, full_frames, _home, _va, _report = lp.build_statsbomb_match(full_paths, _SB360_MATCH_ID)
    actions, home = lp._build_match_actions("statsbomb", _SB360_MATCH_ID, events_paths)
    assert len(full_frames) > 0  # non-vacuity: the full build really did build snapshot frames
    pd.testing.assert_frame_equal(actions, full_actions)
    assert home is not None


def test_build_match_actions_refuses_an_unknown_provider():
    with pytest.raises(ValueError, match="unknown pining provider"):
        lp._build_match_actions("nope", "m", {})


def _no_full_build(*_a, **_k):
    raise AssertionError("the events-only path must never reach the full (tracking) build")


def test_load_match_events_only_yields_frames_none_and_the_full_build_actions(monkeypatch, tmp_path):
    """load_match(events_only=True) end to end (offline; the wrappers no longer carry events_only per
    CDLS-SPEC-29): it requests no tracking artifact, never reaches the full build, and returns
    frames=None with the full build's actions before the time step (ADR-147)."""
    events = dfl_events_with_final_whistle(tmp_path, 2700.5)  # without positions a period ends at its whistle
    full_paths = {"metadata": _IDSSE / "info.xml", "events": events, "tracking": _IDSSE / "positions.xml"}
    full_actions, full_frames, _home = lp._build_idsse(full_paths, None)
    assert len(full_frames) > 0  # non-vacuity: the full build really did build frames

    def _fake_download(provider, match_id, artifacts, token, base_url, tmp_dir, *, use_cache=False, events_only=False):
        assert events_only is True and "tracking" not in lp._artifact_roles(provider, artifacts, events_only=True)
        return {"metadata": _IDSSE / "info.xml", "events": events}

    monkeypatch.setattr(lp, "_download_artifacts", _fake_download)
    monkeypatch.setattr(lp, "_build_match", _no_full_build)  # events-only must never reach the full build

    m = lp.load_match(lp.MatchRef("idsse", "DFL-MAT-J03WMX", {}), events_only=True)
    assert m.frames is None and m.visible_area is None and m.report is None
    _assert_the_full_build_is_the_step_on(m.actions, full_paths, full_actions)


def test_load_matches_default_is_unchanged_full_path(monkeypatch):
    """Hyrum: every existing caller omits events_only and must keep the full (tracking) build."""
    seen: list = []
    monkeypatch.setattr(lp, "_resolve_token", lambda token: "tok")
    monkeypatch.setattr(lp, "_base_url", lambda: "http://x")
    monkeypatch.setattr(lp, "_list_matches", lambda provider, tok, base: [{"id": "m1", "artifacts": {}}])

    def _fake_retry(
        provider,
        match_id,
        artifacts,
        tok,
        base_url,
        tracking_limit,
        *,
        cache_dir=None,
        events_only=False,
        with_velocity=True,
    ):
        seen.append(events_only)
        return pd.DataFrame(), pd.DataFrame({"f": [1]}), "H", None, None

    monkeypatch.setattr(lp, "_build_match_with_retry", _fake_retry)
    out = list(lp.load_matches(providers=["idsse"]))
    assert seen == [False]
    assert len(out) == 1 and out[0][3] is not None


def test_build_match_with_retry_threads_events_only_on_both_paths(monkeypatch, tmp_path):
    """Both the persistent-cache path and the temp-dir path route events-only to the actions build."""
    seen: list = []

    def _fake_download(provider, match_id, artifacts, token, base_url, tmp_dir, *, use_cache=False, events_only=False):
        seen.append(("download", use_cache, events_only))
        return {}

    def _fake_actions(provider, match_id, paths):
        seen.append(("actions", match_id))
        return "A", "H"

    monkeypatch.setattr(lp, "_download_artifacts", _fake_download)
    monkeypatch.setattr(lp, "_build_match_actions", _fake_actions)
    monkeypatch.setattr(lp, "_build_match", _no_full_build)
    expected = ("A", None, "H", None, None)  # no frames, visible area or report
    assert (
        lp._build_match_with_retry("idsse", "m", {}, "t", "u", None, cache_dir=tmp_path, events_only=True) == expected
    )
    assert lp._build_match_with_retry("idsse", "m", {}, "t", "u", None, events_only=True) == expected
    assert seen == [("download", True, True), ("actions", "m"), ("download", False, True), ("actions", "m")]


# --------------------------------------------------------------------------------------------------
# TF-46 Tier-2: per-provider native shot-xG surfaced as the uniform `xg` column (no xG model built)
# --------------------------------------------------------------------------------------------------


def test_normalize_native_xg_renames_coerces_and_no_ops_when_absent():
    a = pd.DataFrame({"type_id": [11, 0], "shot_x_g": ["0.37", None]})
    out = lp._normalize_native_xg(a, "shot_x_g")
    assert "shot_x_g" not in out.columns and "xg" in out.columns
    assert out["xg"].iloc[0] == pytest.approx(0.37)  # native string coerced to float
    assert pd.isna(out["xg"].iloc[1])  # missing native -> NaN, never fabricated
    # absent native column -> no-op; no xg column invented
    assert "xg" not in lp._normalize_native_xg(pd.DataFrame({"type_id": [11]}), "shot_x_g").columns


def test_sb_shot_xg_column_extracts_nested_statsbomb_xg():
    flat = pd.DataFrame({"extra": [{"shot": {"statsbomb_xg": 0.52}}, {"pass": {}}, {}, None]})
    xg = lp._sb_shot_xg_column(flat)
    assert xg.iloc[0] == pytest.approx(0.52)  # nested extra.shot.statsbomb_xg
    # non-shot / empty / non-dict -> missing (pandas coerces the mixed list to float64, so None -> NaN)
    assert pd.isna(xg.iloc[1]) and pd.isna(xg.iloc[2]) and pd.isna(xg.iloc[3])


def test_the_nested_free_kick_and_penalty_xg_paths_give_the_xg():
    """A DFL shot's xG sits in its own ``ShotAtGoal``, or in one nested in a free kick or a penalty: each is ``xg``."""
    from silly_kicks.id_compat import canonical_id_series
    from tests._typed_matches import tables

    given = dict(tables("dfl"))
    events = given["events_dfl"]
    acted = set(canonical_id_series(lp._idsse_actions(given)[0]["original_event_id"]))
    rows = [i for i, event in enumerate(canonical_id_series(events.column("event_id").to_pandas())) if event in acted]
    assert len(rows) >= 3  # non-vacuity: three events that are actions
    values = {"ShotAtGoal@xG": 0.11, "FreeKick/ShotAtGoal@xG": 0.22, "Penalty/ShotAtGoal@xG": 0.33}
    for row, (path, value) in zip(rows, values.items(), strict=False):
        column = [value if i == row else None for i in range(events.num_rows)]
        events = events.set_column(events.schema.get_field_index(path), path, pa.array(column, pa.float64()))
    given["events_dfl"] = events

    xg = lp._idsse_actions(given)[0]

    ids = canonical_id_series(events.column("event_id").to_pandas()).tolist()
    wanted = {ids[row]: value for row, value in zip(rows, values.values(), strict=False)}
    shots = xg.assign(event=canonical_id_series(xg["original_event_id"])).dropna(subset="xg")
    assert dict(zip(shots["event"], shots["xg"], strict=True)) == wanted
    assert xg["xg"].dtype == "float64"
