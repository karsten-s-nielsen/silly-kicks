"""Stage 2 of the bridge check: what the functions of one tree give on the frames that stage 1 saved.

Usage: python -I -B results.py TREE FRAMES_FILE PROVIDER OUT_FOLDER GROUP

GROUP is ``all`` (the links, the corners, the windows; also the pass lanes on DFL), ``features`` (the features, the
models, the frame domains and the readers that this cycle repairs) or ``public`` (the other public functions that take
frames). Each function writes OUT_FOLDER/<name>.pkl: its tables, its report as plain values, and the key columns that
stage 3 joins on. A function that raises writes its error. OUT_FOLDER/GROUP.json has the names. The call forms are those
of the repository's drivers.
"""

# ruff: noqa: N812, S102, S301 -- short module names; the corner driver keeps its path inside ``main``; own pickles only
from __future__ import annotations

import dataclasses
import inspect
import json
import pickle
import sys
import textwrap
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

TREE, FRAMES_FILE, PROVIDER, OUT, GROUP = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
sys.path[:0] = [TREE, f"{TREE}/scripts"]
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from silly_kicks import tracking as T  # noqa: E402
from silly_kicks.xthreat import ExpectedThreat  # noqa: E402

with open(FRAMES_FILE, "rb") as fh:
    saved = pickle.load(fh)
actions, home, frames = saved["actions"].reset_index(drop=True), saved["home"], saved["frames"]
OUT.mkdir(parents=True, exist_ok=True)
xt = ExpectedThreat()
xt.fit(actions)
# A constant shot value, so that the credit family runs on each provider.
shots = actions.assign(probe_xg=np.where(actions["type_id"].isin([11, 12, 13]), 0.1, np.nan))
FRAME = ["game_id", "period_id", "frame_id"]
ROW = [*FRAME, "is_ball", "team_id", "player_id"]


def plain(report) -> dict:
    """The fields of a report that are numbers, words or mappings."""
    if report is None:
        return {}
    fields = {f.name: getattr(report, f.name) for f in dataclasses.fields(report)}
    return {k: v if isinstance(v, (int, float, str, bool)) else str(v) for k, v in fields.items() if len(str(v)) < 900}


ran: list[str] = []


def save(name: str, function, keys=None) -> None:
    """Run one function and write what it gives: a table, ``(table, report)`` or ``({name: table}, report)``."""
    start = time.time()
    try:
        given = function()
        tables, report = given if isinstance(given, tuple) else (given, None)
        if isinstance(tables, pd.Series):
            tables = tables.to_frame("value")
        if isinstance(tables, pd.DataFrame):
            tables = {"": tables}
        report = report if isinstance(report, dict) else plain(report)
        result = {"tables": tables, "report": report, "keys": keys}
    except Exception as error:
        result = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
    with open(OUT / f"{name}.pkl", "wb") as out:
        pickle.dump(result, out, protocol=5)
    ran.append(name)
    print(name, round(time.time() - start, 1), result.get("error", ""), file=sys.stderr, flush=True)


# ---- group "all" -----------------------------------------------------------------------------------------------------


def corner_path():
    """``_match_rows`` of ``validate_corners.py`` and ``_snapshot_rows`` of ``build_corner_routines.py``.

    ``_match_rows`` is a function inside ``main``, so its source runs here with the names that it reads. The two
    bundled models are loaded as ``main`` loads them. The match has no events table here, so the corners of each
    provider come from its actions, as in 4.157.0: one rule for the corners, on two sets of frames.
    """
    from scripts import build_corner_routines, validate_corners
    from silly_kicks import corners as C
    from silly_kicks.id_compat import ids_differ
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    seen, weights = {}, Path(C.__file__).parent

    def windows(*args):
        return seen.setdefault("windows", C.add_corner_windows(*args))

    def encoding(*args, **kwargs):
        return seen.setdefault("encoding", C.compute_corner_run_encoding(*args, **kwargs))

    names = {
        **vars(validate_corners),
        "identify_corners": C.identify_corners,
        "compute_corner_routine_features": C.compute_corner_routine_features,
        "compute_corner_chance_quality": C.compute_corner_chance_quality,
        "add_corner_windows": windows,
        "compute_corner_run_encoding": encoding,
        "detect_ball_contacts": detect_ball_contacts,
        "ids_differ": ids_differ,
        "gi_artifacts": {},
        "zone_model": C.RunZoneModel.load(weights / "_run_zone_weights" / "default"),
        "routine_model": C.CornerRoutineModel.load(weights / "_routine_weights" / "default"),
    }
    source = inspect.getsource(validate_corners.main)
    source = source[source.index("    def _match_rows(") : source.index("    refs, load = pining_source(")]
    exec(textwrap.dedent(source), names)
    item = SimpleNamespace(actions=actions, frames=saved["no_velocity"], provider=PROVIDER, events=None)
    rows = names["_match_rows"](item)
    return {**seen, "rows": rows, "players": build_corner_routines._snapshot_rows(item)}, None


def windows():
    from silly_kicks import coordination as C

    parts = {"period": C.period_windows(frames), "period, 300 s": C.period_windows(frames, length_s=300.0, step_s=60.0)}
    return {**parts, "possession, from the actions": C.possession_windows_from_actions(actions, frames)}, None


if GROUP == "all":
    save("links", lambda: T.link_actions_to_frames(actions, frames), ["action_row"])
    save("corners", corner_path, ["corner_id", "player_id"])
    save("windows", windows, ["game_id", "period_id", "window_id", "window_kind"])
    if PROVIDER == "idsse":
        from silly_kicks.tracking.features import add_cover_shadows

        save("pass lanes", lambda: add_cover_shadows(actions, frames, xt=xt), ["action_id"])

# ---- group "features" ------------------------------------------------------------------------------------------------


def family(name):
    table = T.derive_team_in_possession(frames, T.infer_ball_carrier(frames)) if name == "add_das" else frames
    enriched, report = T.run_tracking_features(shots, table, home_team_id=home, families=[name])
    return enriched[["action_id", *(c for c in enriched if c not in shots)]], {"status": report.family_status.get(name)}


def features():
    enriched, report = T.run_tracking_features(shots, frames, xt=xt, xg_column="probe_xg", home_team_id=home)
    return enriched, dict(report.family_status)


def domain(which):
    from silly_kicks.gkdv import _engine as G
    from silly_kicks.restdefense import _counterfactual as R

    goal_map = T.resolve_defended_goals(frames)
    if which == "gkdv":
        carrier = T.infer_ball_carrier(frames)
        eligible, dropped = G._apply_domain(frames, carrier=carrier, goal_map=goal_map, params=G.GkdvParams())
    else:
        carrier, params = R._pin_carrier(frames, None), R.RestDefenseParams()
        eligible, dropped = R._apply_domain(frames, carrier=carrier, goal_map=goal_map, params=params, which=which)
    reasons = dropped["drop_reason"].value_counts(dropna=False)
    return {"eligible": eligible, "dropped": dropped}, {str(k): int(v) for k, v in reasons.items()}


def receiver():
    """For each action: the name of the model, the name of the proxy, and which input has no position."""
    from silly_kicks.tracking import _receiver as RV

    model = RV.ReceiverModel.load(RV._WEIGHTS_ROOT / "default")
    ids, rows = RV._link_and_index(actions, frames, None)
    no_start, no_position = [], []
    for i, (_, action) in enumerate(actions.iterrows()):
        frame = rows.get(i, ids[i])
        if frame.empty:
            no_start.append(False)
            no_position.append(False)
            continue
        passer = RV._passer_xy(action, frame)
        mates, others = RV._split_players(frame, action["team_id"], action["player_id"], passer_xy=passer)
        no_start.append(bool(np.isnan(passer).any()))
        no_position.append(bool(pd.concat([mates, others])[["x", "y"]].isna().to_numpy().any()))
    table = actions[["action_id", "type_id"]].assign(
        rank=RV.resolve_intended_receiver(actions, frames, model=model).to_numpy(),
        proxy=RV.resolve_intended_receiver(actions, frames).to_numpy(),
        no_start=no_start,
        no_position=no_position,
    )
    training = RV.prepare_receiver_training_data(actions, frames, labeling_strategy="id")
    return {"names": table, "training": training}, None


def played_passes():
    from scripts._rq_corpus import extract_played_passes
    from silly_kicks.tracking import _receiver as RV

    return extract_played_passes(actions, frames, model=RV.ReceiverModel.load(RV._WEIGHTS_ROOT / "default"))


def spells():
    from silly_kicks.causal._confounders import join_layer2_confounders
    from silly_kicks.causal.opportunities import build_opportunities, layer2_config

    config = layer2_config({})
    table = build_opportunities(frames, actions, home_team_id=home, model_metadata={}, config=config)
    if len(table):
        table = join_layer2_confounders(table, frames=frames, actions=actions, home_team_id=home)
    return table.drop(columns="spell_id", errors="ignore")


if GROUP == "features":
    save("features", features, ["action_id"])
    for name in ("add_xshot_occurrence", "add_xcross_attempt", "add_das"):
        save(name, lambda name=name: family(name), ["action_id"])
    for which in ("gkdv", "keeper", "rearguard"):
        save(f"domain {which}", lambda which=which: domain(which), ["period_id", "frame_id"])
    save("receiver", receiver, ["action_id", "candidate_id"])
    save("spells", spells, ["period_id", "entry_frame_id"])
    if PROVIDER == "gradientsports":
        save("played passes", played_passes, ["action_id"])

# ---- group "public" --------------------------------------------------------------------------------------------------

from silly_kicks import coordination as CD  # noqa: E402
from silly_kicks import keeper_identity as KI  # noqa: E402
from silly_kicks.tracking import _ghost_gk as GG  # noqa: E402
from silly_kicks.tracking import _ghost_outfield as GO  # noqa: E402
from silly_kicks.tracking import direction, utils  # noqa: E402


def coordination():
    made = [CD.period_windows(frames), CD.possession_windows_from_actions(actions, frames)]
    params = CD.CoordinationParams(n_surrogates=0)
    given = CD.compute_team_coordination(
        frames, windows=pd.concat(made, ignore_index=True), actions=actions, params=params
    )
    names = ("windows", "pair", "pair_phase", "spectral", "cluster_team", "cluster_player", "team_sync", "rsi")
    return {name: getattr(given, name) for name in names}, given.report


def positioning_gap():
    from silly_kicks.positioning import compute_positioning_gap
    from silly_kicks.positioning._config import PositioningParams, SAParams

    params = PositioningParams(sample_fps=0.2, sa=SAParams(num_iterations=200, patience=50))
    return compute_positioning_gap(frames, xt=xt, params=params)


def territorial_defense():
    from silly_kicks.territorial_defense._compute import compute_territorial_defense

    return compute_territorial_defense(actions, frames, xt=xt, frame_convention="match_ltr")


def rest_defense():
    from silly_kicks.restdefense import compute_rest_defense

    return compute_rest_defense(actions, frames, xt=xt, goal_map=T.resolve_defended_goals(frames))


def keeper_identity():
    identities, report = KI.resolve_keeper_identities(actions, frames, identity="native")
    return KI.add_defending_gk_player_id(actions, identities), report


def restart_coordinates():
    from silly_kicks.spadl import add_restart_coordinates

    return add_restart_coordinates(actions, frames=frames)


def pre_shot_context():
    from silly_kicks.spadl.utils import add_pre_shot_gk_context

    return add_pre_shot_gk_context(actions, frames=frames)


def gk_decision():
    from scripts.validate_gk_decision import _recon_samples
    from silly_kicks.expected_passing import PassCompletionModel

    model = PassCompletionModel.bundled()
    return _recon_samples(actions, frames, xpass=model, convention="match_ltr", reachability=0.85)


def with_keys(given, columns):
    """A training table with its key columns (the last part of what the function gives) and its label."""
    rows, label, keys = given[0].reset_index(drop=True), given[1], given[-1].reset_index(drop=True)
    if isinstance(label, pd.DataFrame):
        label = label.reset_index(drop=True).add_prefix("label_")
    else:
        label = pd.DataFrame({"label": np.asarray(label)})
    held = [c for c in columns if c in keys]
    return pd.concat([rows[[c for c in rows if c not in columns]], keys[held], label], axis=1)


def xshot_rows():
    from silly_kicks.tracking._xshot_occurrence import prepare_xshot_training_data

    return with_keys(prepare_xshot_training_data(frames, actions, home_team_id=home, return_keys=True), FRAME)


def xcross_rows():
    from silly_kicks.tracking._xcross_attempt import prepare_xcross_training_data

    return with_keys(prepare_xcross_training_data(frames, actions, home_team_id=home, return_meta=True), FRAME)


def keeper_ghost_rows():
    given = GG.prepare_ghost_gk_training_data(frames, home_team_id=home, actions=actions, return_meta=True)
    return with_keys(given, [*FRAME, "gk_team_id"])


def outfield_ghost_rows():
    carrier = T.infer_ball_carrier(frames)[[*FRAME, "ball_carrier_team_id"]]
    return GO.prepare_ghost_outfield_training_data(frames, actions, home_team_id=home, carrier=carrier, both_teams=True)


def gkdv_ghosts():
    """The carrier, the frames with the team in possession, and what ``build_ghost_frames`` gives on them."""
    from silly_kicks.gkdv import build_ghost_frames

    carrier = T.infer_ball_carrier(frames)
    table = T.derive_team_in_possession(frames, carrier)
    return table, *build_ghost_frames(table, home_team_id=home, carrier=carrier)


def gkdv_ghost_frames():
    _, _, provenance, report = gkdv_ghosts()
    return provenance, report


def gkdv_arms():
    """The two arms of GKDV on the first 60 scored frames."""
    from scripts.build_gkdv_arm_values import _attacking_team_id, _frame_slice
    from silly_kicks.gkdv import delta_das, delta_threat_suppression
    from silly_kicks.id_compat import ids_equal

    table, ghosts, provenance, _ = gkdv_ghosts()
    goal_map, rows = T.resolve_defended_goals(table), []
    scored = provenance[provenance["drop_reason"].isna()].reset_index(drop=True)
    own = np.asarray(ids_equal(scored["gk_team_id"], scored["defending_team_id"]), dtype=bool)
    for row in scored[own].iloc[:60].to_dict("records"):
        key = (row["game_id"], row["period_id"], row["frame_id"])
        actual, ghost = _frame_slice(table, *key), _frame_slice(ghosts, *key)
        team = _attacking_team_id(actual, row["defending_team_id"])
        if team is None:
            continue
        das = delta_das(actual, ghost, attacking_team_id=team)
        threat = delta_threat_suppression(actual, ghost, attacking_team_id=team, xt=xt, goal_map=goal_map)
        rows.append({**dict(zip(FRAME, key, strict=True)), "das": float(das), "threat": float(threat)})
    return pd.DataFrame(rows)


def rest_ghosts(which):
    from silly_kicks.restdefense import _arms

    shared = {"goal_map": T.resolve_defended_goals(frames), "xt": xt, "home_team_id": home}
    if which == "keeper":
        model = GG.GhostGkModel.from_variant("sweeper")
        return _arms.rest_defense_gk_deterrent(actions, frames, ghost_gk_model=model, **shared)
    model = GO.GhostOutfieldModel.from_variant("default")
    return _arms.rest_defense_outfield_deterrent(actions, frames, ghost_outfield_model=model, **shared)


def checks():
    """The text of each diagnosis, in a column of its own. A refusal is a text too (a shoot-out has no frames)."""
    from silly_kicks.spadl._coordinate_diagnosis import diagnose_coordinates

    texts = {"coordinates": str(diagnose_coordinates(actions, frames))}
    for what in ("velocity_regime", "time_base", "z_provenance", "gk_position_clamp"):
        name = f"validate_{what}"
        check = getattr(T, name, None) or getattr(utils, name)
        try:
            texts[name] = str(check(actions, frames) if name == "validate_time_base" else check(frames))
        except ValueError as error:
            texts[name] = f"ValueError: {error}"
    return pd.DataFrame([texts])


def first_period(table=frames):
    """The functions that work on each row run on period 1 only."""
    return table[table["period_id"] == 1].reset_index(drop=True)


def around_events():
    given = utils.slice_around_event(actions, frames, pre_seconds=0.5, post_seconds=0.5)
    return given[["action_id", *ROW, "x", "y", "time_offset_seconds"]]


def shape_graphs():
    from silly_kicks.tracking._shape_graph import compute_shape_graphs

    given = compute_shape_graphs(first_period())
    parts = {f.name: getattr(given, f.name) for f in dataclasses.fields(given)}
    return {name: part for name, part in parts.items() if isinstance(part, pd.DataFrame)}, None


def vaep():
    from silly_kicks.tracking.features import tracking_default_xfns
    from silly_kicks.vaep import VAEP
    from silly_kicks.vaep.features import startpolar

    game = pd.Series({"game_id": actions["game_id"].iloc[0], "home_team_id": home})
    model = VAEP(xfns=[startpolar, *tracking_default_xfns])
    return model.compute_features(game, actions, frames=frames, frames_convention="ltr")


if GROUP == "public":
    from silly_kicks.metric_contracts import METRIC_CONTRACTS
    from silly_kicks.tracking._collective import compute_collective_variables
    from silly_kicks.tracking._receiver import intended_receiver_positions
    from silly_kicks.tracking._stoppages import training_frame_mask
    from silly_kicks.tracking.preprocess._butterworth import resample_frames
    from silly_kicks.tracking.preprocess._guard import apply_plausibility_guard
    from silly_kicks.tracking.preprocess._interpolation import interpolate_frames

    contracts = [contract for name, contract in METRIC_CONTRACTS.items() if name.startswith("coordination_")]
    save("coordination", coordination, list(dict.fromkeys(key for contract in contracts for key in contract["keys"])))
    save("collective variables", lambda: compute_collective_variables(frames), [*FRAME, "team_id"])
    by_start = ["game_id", "period_id", "start_time_s"]
    save("possession windows from frames", lambda: CD.possession_windows_from_frames(frames), by_start)
    save("positioning gap", positioning_gap, [*FRAME, "team_id"])
    save("territorial defense", territorial_defense, ["game_id", "player_id"])
    save("rest defense", rest_defense, ["game_id", "period_id", "action_id", "frame_id", "team_id", "possession_id"])
    save("keeper identity", keeper_identity, ["action_id"])
    save("restart coordinates", restart_coordinates, ["action_id"])
    save("pre-shot keeper context", pre_shot_context, ["action_id"])
    save("keeper decision", gk_decision, ["game_id", "action_id", "player_id"])
    save("training rows xShot", xshot_rows, FRAME)
    save("training rows xCross", xcross_rows, FRAME)
    save("training rows keeper ghost", keeper_ghost_rows, [*FRAME, "gk_team_id"])
    side = ["team_id", "defending_team_id", "player_id", "slot", "rank"]
    save("training rows outfield ghost", outfield_ghost_rows, [*FRAME, *side])
    save("GKDV ghost frames", gkdv_ghost_frames, [*FRAME, "gk_team_id"])
    save("GKDV arms, 60 frames", gkdv_arms, FRAME)
    for which in ("outfield", "keeper"):
        keys = ["game_id", "period_id", "action_id", "frame_id", "team_id"]
        save(f"rest defense ghosts {which}", lambda which=which: rest_ghosts(which), keys)
    save("checks", checks)
    save("slice_around_event", around_events, ["action_id", *ROW])
    save("elastic links", lambda: utils.link_actions_to_frames_elastic(actions, frames), ["action_row"])
    save("intended receiver", lambda: intended_receiver_positions(actions, frames))
    ghost_keys = [*FRAME, "gk_team_id", "team_id", "player_id"]
    save("compute_ghost_gk", lambda: GG.compute_ghost_gk(first_period(), home_team_id=home), ghost_keys)
    save("shape graphs of all frames", shape_graphs, [*FRAME, "team_id", "player_id"])
    save("VAEP features with frames", vaep)
    save("resample_frames", lambda: resample_frames(first_period(), 5.0), ROW)
    save("interpolate_frames", lambda: interpolate_frames(first_period()), ROW)
    save("apply_plausibility_guard", lambda: apply_plausibility_guard(first_period()), ROW)
    save("play_left_to_right", lambda: utils.play_left_to_right(frames, home), ROW)
    geometry = direction.orient_frames_to_ltr_by_geometry
    save("orient_frames_to_ltr_by_geometry", lambda: geometry(frames, home_team_id=home), ROW)
    save("filter_extratime_frames", lambda: utils.filter_extratime_frames(frames, label="check"), ROW)
    save("training_frame_mask", lambda: frames[ROW].assign(keep=training_frame_mask(frames, horizon_seconds=1.0)), ROW)

(OUT / f"{GROUP}.json").write_text(json.dumps(ran), encoding="utf-8")
