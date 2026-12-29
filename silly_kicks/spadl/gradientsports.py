"""Gradient Sports (formerly PFF FC) DataFrame SPADL converter.

Converts already-flattened Gradient Sports events DataFrames (e.g., produced
from the public WC 2022 release JSON via ``pd.json_normalize`` + a roster
join) to SPADL actions.

Event vocabulary (recognized as input)
--------------------------------------

Gradient Sports events have a hierarchical shape: ``gameEvents`` envelope
(high-level game-event class: OTB / OUT / SUB / FIRSTKICKOFF / SECONDKICKOFF /
THIRDKICKOFF / FOURTHKICKOFF / END / FOUL / OFF / ON / G) +
``possessionEvents`` payload (detailed possession-event class: PA / SH / CR /
CL / BC / CH / RE / TC / IT / FO) + per-event ``fouls`` dict. Each top-level
event JSON list element flattens to one row in the events DataFrame consumed
here. (Note: ``fouls`` is a single dict per event, not a JSON array.)

The converter dispatches on the tuple ``(game_event_type,
possession_event_type, set_piece_type)``. See the spec at
``docs/superpowers/specs/2026-04-30-pff-fc-events-converter-design.md`` § 4.4
for the full mapping table.

Coordinate system
-----------------

Source coordinates are pitch-centered meters (origin at center spot,
x ∈ ~[-52.5, 52.5], y ∈ ~[-34, 34]). The converter translates to SPADL's
bottom-left-origin meters (x ∈ [0, 105], y ∈ [0, 68]) and applies per-period
direction-of-play normalization so all teams attack left-to-right (the
standard SPADL invariant).

Coordinates reflect actual on-field direction (which switches between
periods); the converter therefore requires explicit direction parameters
(``home_team_start_left`` and, when ET is present, ``home_team_start_left_extratime``).
Both come from metadata JSON (``homeTeamStartLeft``, ``homeTeamStartLeftExtraTime``).

ADR-001: identifier conventions are sacred (silly-kicks 2.0.0)
---------------------------------------------------------------

The converter never overrides ``team_id`` / ``player_id`` from the
on-the-ball actor (``gameEvents.playerId``). Tackle winner/loser
qualifier values (``challenge_winner_player_id`` / ``challenger_player_id``)
surface via dedicated output columns.

``team_id`` / ``player_id`` mirror the canonical ``gameEvents`` actor and are
nullable ``Int64``: on the null-actor duel/foul events (``OTB``+``CH``
challenges — a two-sided 50/50 duel with no single owning team — and dedicated
``FOUL``+``FO`` fouls) both ``gameEvents.teamId`` AND ``playerId`` are NULL, so
both output ids are ``NaN`` — NEVER a sentinel ``0`` (a non-NaN sentinel
masquerades as a real id and crashes downstream id-resolution; lakehouse
outage 2026-06-11). Synthesizing ``team_id`` from the duel/foul *qualifiers* is
exactly the ADR-001 violation this contract forbids; the qualifier teams
remain in the dedicated columns below:

==========================  ============================================
Output column               Qualifier source
==========================  ============================================
``tackle_winner_player_id`` ``challenge_winner_player_id``
``tackle_winner_team_id``   ``challenge_winner_team_id``  (caller-supplied via roster join)
``tackle_loser_player_id``  derived: challenger_player_id if winner != challenger
                              else event row's player_id
``tackle_loser_team_id``    derived: same logic on team_id
==========================  ============================================

The output schema is :data:`silly_kicks.spadl.GRADIENTSPORTS_SPADL_COLUMNS`
(extends :data:`silly_kicks.spadl.SPADL_COLUMNS` with the 4 tackle columns).
"""

import warnings
from collections import Counter
from collections.abc import Iterable

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values
from silly_kicks.id_compat import ids_differ, ids_equal, ids_isin
from silly_kicks.tracking import direction

from . import config as spadlconfig
from ._goals import SHOOTOUT_PERIOD
from .base import (
    _derive_end_coordinates,
    _known_goalkeepers,
    _native_cross_flag,
    classify_deliveries,
    sort_actions_chronologically,
)
from .orientation import PER_PERIOD_ABSOLUTE, to_spadl_ltr, validate_input_convention
from .schema import GRADIENTSPORTS_SPADL_COLUMNS, ConversionReport
from .utils import _blocked_flag, _finalize_output, _validate_input_columns, _validate_preserve_native

# ---------------------------------------------------------------------------
# Required input columns (raise ValueError if any are missing)
# ---------------------------------------------------------------------------
EXPECTED_INPUT_COLUMNS: frozenset[str] = frozenset(
    {
        # Identification & timing
        "game_id",
        "event_id",
        "possession_event_id",
        "period_id",
        # The possession event's own video time (raw GS ``eventTime``), present on every event (144,541 of
        # 144,541 in the 64 cached WC2022 matches). ``time_seconds`` is ``event_time`` minus the period's
        # kickoff ``start_time``: period-relative (ADR-017) and equal to PFF's own frame sync within 0.067 s
        # (ADR-133). The input ``startGameClock`` is not read.
        "event_time",
        # The game event's start video time (raw GS ``startTime``): the kickoff anchor and the first sort
        # tiebreak (ADR-065).
        "start_time",
        "team_id",
        "player_id",
        # Event-class dispatch keys
        "game_event_type",
        "possession_event_type",
        "set_piece_type",
        # Ball position (centered meters)
        "ball_x",
        "ball_y",
        # Body part / pass / cross qualifiers
        "body_type",
        "initial_body_type",  # of the first touch
        "ball_height_type",
        "pass_outcome_type",
        "pass_type",
        "incompletion_reason_type",
        "cross_outcome_type",
        "cross_type",
        "cross_zone_type",
        # Shot qualifiers
        "shot_outcome_type",
        "shot_type",
        "shot_nature_type",
        "shot_initial_height_type",
        "save_height_type",
        "save_rebound_type",
        "keeper_player_id",  # the keeper whom a shot names
        # Carry / dribble qualifiers
        "carry_type",
        "ball_carry_outcome",
        "carry_intent",
        "carry_defender_player_id",
        # Challenge / tackle qualifiers (carries actor IDs only as players;
        # caller supplies team affiliation via roster join — see § 4.5 of spec)
        "challenge_type",
        "challenge_outcome_type",
        "challenger_player_id",
        "challenger_team_id",
        "challenge_winner_player_id",
        "challenge_winner_team_id",
        "tackle_attempt_type",
        # Clearance / rebound / GK / touch qualifiers
        "clearance_outcome_type",
        "rebound_outcome_type",
        "touch_outcome_type",
        "touch_type",
        # Foul (one event row has at most one fouls[0] entry; flatten)
        "foul_type",
        "on_field_offense_type",
        "final_offense_type",
        "on_field_foul_outcome_type",
        "final_foul_outcome_type",
    }
)


# ---------------------------------------------------------------------------
# Vectorized dispatch helpers
# ---------------------------------------------------------------------------
def _dispatch_bodypart(body_type: pd.Series) -> np.ndarray:
    """Map Gradient Sports body_type codes to SPADL bodypart_id (vectorized).

    Mapping: L → foot_left, R → foot_right, HE and H → head, O → other, null → foot.
    """
    mapping: dict[object, str] = {
        "L": "foot_left",
        "R": "foot_right",
        "H": "head",
        "HE": "head",
        "O": "other",
    }
    name_series = body_type.map(mapping).fillna("foot")
    return name_series.map(spadlconfig.bodypart_id).astype("int64").to_numpy()


#: The codes of a first touch with the hands. The provider's list of the codes was not found: on a sample of ten matches
#: keepers alone have them.
_HANDS = ("CA", "TWOHANDS")

#: The order of the events within one time (ADR-065).
_TIEBREAK = ("start_time", "possession_event_id", "event_id")


def _dispatch_actiontype_resultid(events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized dispatch from
    ``(game_event_type, possession_event_type, set_piece_type)`` to
    ``(type_id, result_id)`` per row.

    type_id defaults to ``non_action``; result_id defaults to ``fail``.
    A rebound and a receipt get the names of :func:`_touch_actions`.
    """
    ge = events["game_event_type"].fillna("").to_numpy()
    pe = events["possession_event_type"].fillna("").to_numpy()
    sp = events["set_piece_type"].fillna("").to_numpy()
    pass_outcome = events["pass_outcome_type"].fillna("").to_numpy()
    cross_outcome = events["cross_outcome_type"].fillna("").to_numpy()
    shot_outcome = events["shot_outcome_type"].fillna("").to_numpy()
    foul_outcome = events["final_foul_outcome_type"].fillna("").to_numpy()

    at_ids = spadlconfig.actiontype_id
    rs_ids = spadlconfig.result_id

    # type_id dispatch — top-down priority (np.select picks first match).
    type_conds = [
        (ge == "OTB") & (pe == "PA") & (sp == "F"),
        (ge == "OTB") & (pe == "PA") & (sp == "C"),
        (ge == "OTB") & (pe == "PA") & (sp == "T"),
        (ge == "OTB") & (pe == "PA") & (sp == "G"),
        (ge == "OTB") & (pe == "PA"),  # PA + O / K / unknown → pass
        (ge == "OTB") & (pe == "CR") & (sp == "F"),
        (ge == "OTB") & (pe == "CR") & (sp == "C"),
        (ge == "OTB") & (pe == "CR"),  # CR + O / others → cross
        (ge == "OTB") & (pe == "SH") & (sp == "F"),
        (ge == "OTB") & (pe == "SH") & (sp == "P"),
        (ge == "OTB") & (pe == "SH"),  # SH + O / K / others → shot
        (ge == "OTB") & (pe == "CL"),
        (ge == "OTB") & (pe == "BC"),
        (ge == "OTB") & (pe == "CH"),
        (ge == "OTB") & (pe == "TC"),
    ]
    type_choices = [
        at_ids["freekick_short"],
        at_ids["corner_short"],
        at_ids["throw_in"],
        at_ids["goalkick"],
        at_ids["pass"],
        at_ids["freekick_crossed"],
        at_ids["corner_crossed"],
        at_ids["cross"],
        at_ids["shot_freekick"],
        at_ids["shot_penalty"],
        at_ids["shot"],
        at_ids["clearance"],
        at_ids["dribble"],
        at_ids["tackle"],
        at_ids["bad_touch"],
    ]
    type_id_arr = np.select(type_conds, type_choices, default=at_ids["non_action"]).astype("int64")

    touch_type, touch_result = events["__touch_type__"].to_numpy(), events["__touch_result__"].to_numpy()
    is_touch = touch_type != ""
    type_id_arr[is_touch] = [at_ids[name] for name in touch_type[is_touch]]

    # Component 1 (ADR-0NN): RE + shotOutcome "G" is an OWN GOAL -> bad_touch + owngoal. Provisional
    # here; the post-LTR geometry tripwire in convert_to_actions validates/reverts. Priority over the
    # type of the rebound. Scorer (gameEvents.playerId = rebounderPlayerId) and
    # conceding team are kept unchanged (ADR-001); the owngoal RESULT carries credit-the-opponent.
    is_owngoal = (pe == "RE") & (shot_outcome == "G")
    type_id_arr = np.where(is_owngoal, at_ids["bad_touch"], type_id_arr).astype("int64")

    # result_id dispatch.
    is_pass_class = (pe == "PA") | (pe == "CR")
    pass_success = is_pass_class & ((pass_outcome == "C") | (cross_outcome == "C"))  # noqa: S105

    is_shot = pe == "SH"
    shot_goal = is_shot & (shot_outcome == "G")
    # shot_outcome_type "O" is OFF-TARGET (not own-goal). The four main shot
    # outcomes are G=goal / S=saved / O=off-target / B=blocked; only "G" is a
    # success. Verified against the full PFF FC / Gradient Sports WC2022 feed (64
    # matches): "G" counts reproduce every scoreline + shootout tally, while a 0-0
    # match (MAR-ESP) carries O=10 and "O" recurs 4-17x every match — impossible
    # for own goals. Own goals surface under "G"; "shot_outcome_type" alone cannot
    # distinguish them, so the converter maps NO shot outcome to `owngoal` (correct
    # own-goal attribution is an open item pending the PFF FC codebook). All non-"G"
    # shot outcomes fall through to the `fail` default below.

    is_yellow = pd.Series(foul_outcome).str.startswith(("Y", "2Y")).fillna(False).to_numpy()
    is_red = pd.Series(foul_outcome).str.startswith(("R", "SR")).fillna(False).to_numpy()

    # Ball-carry result from the native ballCarryOutcome (PR-S117, ADR-018 amendment).
    # Live WC2022 vocabulary is {R, L} (probed 2026-07-17, 4 matches, field present on
    # 100% of BC rows): R = retained -> success, L = lost -> fail. Cross-checked against
    # the converted stream's next-touch team. Without this condition every BC carry fell
    # through to the `fail` default, structurally excluding GS dribbles from every
    # completion-gated consumer (packing's completion gate; xT/xtgk success-filtered
    # move-sets; VAEP result features). Unknown/absent tokens fall through to `fail`
    # (this converter's exact-token allowlist style, matching pass/cross "C" and shot
    # "G"); the owner-gated packing e2e gates the in-domain dribble share, so a future
    # feed that drops or renames the field fails loudly there instead of mass-failing
    # silently. Lowest np.select priority: card results keep precedence by design.
    carry_outcome = events["ball_carry_outcome"].fillna("").to_numpy()
    carry_success = (pe == "BC") & (carry_outcome == "R")

    result_conds = [pass_success, shot_goal, is_owngoal, is_yellow, is_red, carry_success]
    result_choices = [
        rs_ids["success"],
        rs_ids["success"],
        rs_ids["owngoal"],
        rs_ids["yellow_card"],
        rs_ids["red_card"],
        rs_ids["success"],
    ]
    result_id_arr = np.select(result_conds, result_choices, default=rs_ids["fail"]).astype("int64")

    # A card on the event of a rebound or of a receipt belongs to the row of the foul.
    keeps_its_own = is_touch & ~is_owngoal
    result_id_arr[keeps_its_own] = [rs_ids[name] for name in touch_result[keeps_its_own]]

    return type_id_arr, result_id_arr


def _reset_synthetic_end(rows: pd.DataFrame) -> pd.DataFrame:
    """Give a synthesized row its OWN placeholder end, never the parent's derived one.

    Both synthesis sites ``.copy()`` a parent row and overwrite ``type_id``, and both run
    AFTER ``_derive_end_coordinates``. The parent is pass-class -- a ``PA`` carrying an
    inline foul, or the ``CR`` of a cross-goal -- so its ``end_x``/``end_y`` have already been
    rewritten to the NEXT action's start. The synthesized row is ``foul`` or ``shot``, and
    NEITHER is in ``_DERIVE_END_TYPE_IDS``: those types keep ``end == start`` by contract.
    Copying the parent wholesale therefore lands a pass-class destination on a type that must
    not have one, and it reads downstream as a shot or foul that travelled.

    Measured on the committed synthetic fixture: all three synthesized rows carried an
    inherited end. The two fouls had been wrong since the row was introduced -- their parents
    are mid-period passes, so a next action always existed -- and were invisible because
    ``test_shots_tackles_keeper_saves_end_equals_start`` does not include ``foul`` in its type
    set. The cross-goal shot read correctly only by accident: its parent was the last period-1
    event surviving exclusion, so derivation had no next action to reach for. Adding any later
    period-1 event exposes it, which is exactly what the input-convention reshape did.
    """
    out = rows.copy()
    out["end_x"] = out["start_x"]
    out["end_y"] = out["start_y"]
    return out


def _resolve_team_ids(events: pd.DataFrame) -> pd.arrays.IntegerArray:
    """Resolve per-row ``team_id`` as nullable ``Int64`` (ADR-001-compliant).

    ``team_id`` mirrors the canonical ``gameEvents`` actor verbatim. On the
    Gradient Sports feed the actor is genuinely absent on the *null-actor* duel
    and foul events (``OTB``+``CH`` challenges — a two-sided 50/50 duel with no
    single owning team — and dedicated ``FOUL``+``FO`` fouls); both
    ``gameEvents.teamId`` AND ``gameEvents.playerId`` are NULL there. Those rows
    MUST carry ``NaN`` ``team_id``, never a sentinel ``0`` (a non-NaN sentinel
    masquerades as a real team id, bypasses every downstream ``pd.isna``
    NaN-route, and crashes the strict opponent-resolution guard).

    Self-heal (ADR-001-legal canonical→canonical): where a row has a real
    ``player_id`` (the canonical actor) but a NULL ``team_id``, derive the team
    from that player's other same-match rows — a player belongs to exactly one
    team per match. This keys ONLY on the canonical ``player_id`` column, NEVER
    on a duel/foul *qualifier* (``challenger`` / ``winner`` / ``culprit``);
    synthesizing ``team_id`` from a qualifier is the ADR-001 violation this
    contract exists to prevent. An ambiguous mapping (a player attributed to >1
    team in the match) raises rather than guesses. Rows with no canonical player
    stay ``NaN``.
    """
    team = events["team_id"].astype("Int64").reset_index(drop=True)
    player = events["player_id"].astype("Int64").reset_index(drop=True)

    needs_fill = (team.isna() & player.notna()).to_numpy()
    if not needs_fill.any():
        return team.array  # type: ignore[return-value]

    needed_players = set(player[needs_fill].dropna().tolist())
    attributed = pd.DataFrame({"player_id": player[team.notna()], "team_id": team[team.notna()]}).dropna()
    attributed = attributed[attributed["player_id"].isin(needed_players)]
    if attributed.empty:
        return team.array  # type: ignore[return-value]  # nothing resolvable; rows stay NaN

    teams_per_player = attributed.groupby("player_id")["team_id"].nunique()
    ambiguous = sorted(teams_per_player[teams_per_player > 1].index.tolist())
    if ambiguous:
        raise ValueError(
            "gradientsports: ambiguous canonical player->team mapping — player_id(s) "
            f"{ambiguous} attributed to more than one team in the same match; refusing "
            "to guess team_id (the ADR-001 self-heal requires a unique team per player)."
        )
    mapping = attributed.drop_duplicates("player_id").set_index("player_id")["team_id"]
    fill_vals = player[needs_fill].map(mapping)  # NaN where player_id not in the map
    team.loc[needs_fill] = fill_vals.to_numpy()
    return team.array  # type: ignore[return-value]


#: The kickoff game event of each period, whose ``start_time`` anchors that period's clock (ADR-133).
_KICKOFF_GAME_EVENT = {1: "FIRSTKICKOFF", 2: "SECONDKICKOFF", 3: "THIRDKICKOFF", 4: "FOURTHKICKOFF"}


def _split_shootout(events: pd.DataFrame) -> pd.DataFrame:
    """A shoot-out as ``SHOOTOUT_PERIOD`` (ADR-138): the feed keeps its rows in the last period, after the period's
    END game event. It tracks no further and repeats the END row's ball position on them: that is no position."""
    period = events["period_id"]
    end = events[period.eq(period.max()) & events["game_event_type"].eq("END")]
    after = period.eq(period.max()) & events["start_time"].gt(end["start_time"].max())
    if not after.any():
        return events
    pos = ["ball_x", "ball_y"]
    frozen = after & events[pos].eq(end[pos].iloc[end["start_time"].to_numpy().argmax()]).all(axis=1)
    out = events.assign(period_id=period.mask(after, SHOOTOUT_PERIOD))
    out.loc[frozen, pos] = np.nan
    return out


def _period_anchors(events: pd.DataFrame) -> dict[int, float]:
    """Per period, the video time its clock counts from (ADR-133).

    Periods 1-4: the ``start_time`` of the period's kickoff game event. Period 5 (the shoot-out, ``_split_shootout``):
    the first ``start_time`` of its rows. Read on the full input, before the exclusion filter drops the kickoffs.
    """
    ge = events["game_event_type"].fillna("").to_numpy()
    period = float_values(events["period_id"])
    start = events["start_time"].to_numpy(dtype="float64")
    anchors: dict[int, float] = {}
    for p, kickoff in _KICKOFF_GAME_EVENT.items():
        hit = (period == p) & (ge == kickoff) & np.isfinite(start)
        if hit.any():
            anchors[p] = float(start[hit].min())
    shootout = (period == SHOOTOUT_PERIOD) & np.isfinite(start)
    if shootout.any():
        anchors[SHOOTOUT_PERIOD] = float(start[shootout].min())
    return anchors


def _touch_actions(
    events: pd.DataFrame, voided: np.ndarray, goalkeeper_ids: frozenset[int | str]
) -> tuple[np.ndarray, np.ndarray]:
    """The SPADL type and result, by name, of each rebound (``RE``) and of each receipt (``IT``) that is an action of a
    keeper; ``""`` on each other row.

    A receipt of a keeper is a save where the possession event before it is a saved shot that names this keeper.
    Another receipt with the hands is a claim after a cross event of the other team, and a pick-up else. A rebound of
    a keeper is a save, with ``success`` after a saved shot. A rebound of another player is an interception, with
    ``success`` where the next event is a possession event of the own team. A neighbour is of the same period, and a
    voided event is none.
    """
    rows = events.assign(__row__=np.arange(len(events)))[~voided]
    rows = sort_actions_chronologically(rows, by=("game_id", "period_id", "event_time"), tiebreak=_TIEBREAK)
    in_play = rows["game_event_type"].fillna("") == "OTB"
    kind = rows["possession_event_type"].fillna("")
    rows["__team__"] = pd.Series(_resolve_team_ids(rows[kind != ""]), index=rows.index[kind != ""])
    period = ["game_id", "period_id"]
    after = rows.groupby(period)["__team__"].shift(-1)
    of_before = ["possession_event_type", "shot_outcome_type", "keeper_player_id", "__team__"]
    before = rows[kind != ""].groupby(period)[of_before].shift().reindex(rows.index)
    saved = (before["possession_event_type"].fillna("") == "SH") & (before["shot_outcome_type"].fillna("") == "S")
    crossed = before["possession_event_type"].fillna("") == "CR"
    keeper = ids_isin(rows["player_id"], goalkeeper_ids)

    rebound, receipt = in_play & (kind == "RE"), in_play & (kind == "IT") & keeper
    hands = receipt & rows["initial_body_type"].isin(_HANDS)
    rules = [
        (receipt & saved & ids_equal(before["keeper_player_id"], rows["player_id"]), "keeper_save", "success"),
        (hands & crossed & ids_differ(before["__team__"], rows["__team__"]), "keeper_claim", "success"),
        (hands, "keeper_pick_up", "success"),
        (rebound & keeper & saved, "keeper_save", "success"),
        (rebound & keeper, "keeper_save", "fail"),
        (rebound & ids_equal(rows["__team__"], after), "interception", "success"),
        (rebound, "interception", "fail"),
    ]
    types, results = np.full(len(events), "", dtype=object), np.full(len(events), "", dtype=object)
    for rule, type_name, result_name in reversed(rules):  # the first rule that holds decides
        types[rows.loc[rule, "__row__"]], results[rows.loc[rule, "__row__"]] = type_name, result_name
    return types, results


def _event_clock_time_seconds(events: pd.DataFrame, anchors: dict[int, float]) -> np.ndarray:
    """``event_time - anchor[period]`` for the converted rows: period-relative (ADR-017; ADR-133).

    Raises ``ValueError`` for a period with converted rows but no anchor, a NaN ``event_time``, or an event before
    its period's kickoff (``time_seconds`` is non-negative, ``spadl/schema.py``; none occurs in the 64 cached
    WC2022 matches, so one is a data defect).
    """
    period = float_values(events["period_id"])  # an event with no period has no kickoff and no time (ADR-141)
    missing = sorted({int(p) for p in period if p == p and int(p) not in anchors})
    if missing:
        raise ValueError(
            f"gradientsports: no kickoff event for period {', '.join(map(str, missing))}; time_seconds is the "
            "possession event's "
            "time since its period's kickoff (event_time - kickoff start_time, ADR-133). Supply the "
            "FIRSTKICKOFF..FOURTHKICKOFF game events."
        )
    event_time = events["event_time"].to_numpy(dtype="float64")
    if np.isnan(event_time).any():
        bad = events.loc[np.isnan(event_time), "event_id"].tolist()[:5]
        raise ValueError(f"gradientsports: converted event(s) {bad} have no event_time (raw GS eventTime).")
    t = event_time - np.array([anchors[int(p)] if p == p else np.nan for p in period], dtype="float64")
    if (t < 0).any():
        i = int(np.flatnonzero(t < 0)[0])
        raise ValueError(
            f"gradientsports: event {events['event_id'].iloc[i]} in period {int(period[i])} lies {-t[i]:.3f} s "
            "before its period's kickoff; time_seconds would be negative."
        )
    return t


def convert_to_actions(
    events: pd.DataFrame,
    home_team_id: int,
    home_team_start_left: bool,
    home_team_start_left_extratime: bool | None = None,
    preserve_native: list[str] | None = None,
    *,
    goalkeeper_ids: Iterable[int | str],
) -> tuple[pd.DataFrame, ConversionReport]:
    """Convert a flattened Gradient Sports events DataFrame to SPADL actions.

    Parameters
    ----------
    events : pd.DataFrame
        Gradient Sports events DataFrame. Required columns:
        :data:`EXPECTED_INPUT_COLUMNS`.
    home_team_id : int
        Home-team identifier (``homeTeam.id`` from metadata JSON).
    home_team_start_left : bool
        Whether the home team attacks toward the left goal in period 1
        (``homeTeamStartLeft`` from metadata JSON). Drives per-period
        direction-of-play normalization.
    home_team_start_left_extratime : bool or None, default None
        Same flag for ET periods 3/4 (``homeTeamStartLeftExtraTime`` from
        metadata JSON). Required only if the events span ET; raises
        ``ValueError`` if events have ``period_id`` ∈ {3, 4} but this is
        ``None``.
    preserve_native : list[str] or None, default None
        Optional input columns to passthrough into the output unchanged.
    goalkeeper_ids : iterable of int or str
        The ids of the goalkeepers of the match, of both teams. A save, a claim and a pick-up belong to one of them.
        The converter warns if no given keeper is a player of ``events``, and no action is then of a keeper.

    Returns
    -------
    tuple[pd.DataFrame, ConversionReport]
        SPADL actions matching :data:`silly_kicks.spadl.GRADIENTSPORTS_SPADL_COLUMNS`
        and a ConversionReport audit trail.

    Raises
    ------
    ValueError
        If any column in :data:`EXPECTED_INPUT_COLUMNS` is missing from
        ``events``, or if ``period_id`` 3/4 rows exist but
        ``home_team_start_left_extratime`` is ``None``, or if ``goalkeeper_ids`` is ``None`` or a text. Also (ADR-133):
        a period 1-4 that holds a converted event but no kickoff game event,
        a converted event with a NaN ``event_time``, or a converted event
        before its period's kickoff (``time_seconds`` is
        ``event_time - kickoff start_time``, period-relative).

    Notes
    -----
    Deliveries follow :func:`silly_kicks.spadl.base.classify_deliveries` and its event-only limits (ADR-133).
    Gradient Sports' own label (``CR``) is kept in ``cross_native``. Two actions can have one ``original_event_id``:
    it is the game event, which can hold several possession events.

    Examples
    --------
    Convert a single match's events to SPADL::

        from silly_kicks.spadl import gradientsports
        keepers = {r["player"]["id"] for r in roster if r["positionGroupType"] == "GK"}
        actions, report = gradientsports.convert_to_actions(
            events,
            home_team_id=366,             # Netherlands in WC 2022 NED-USA
            home_team_start_left=True,    # from match metadata
            goalkeeper_ids=keepers,
        )
        assert not report.has_unrecognized
    """
    _validate_input_columns(events, set(EXPECTED_INPUT_COLUMNS), provider="gradientsports")
    _validate_preserve_native(events, preserve_native, provider="gradientsports", schema=GRADIENTSPORTS_SPADL_COLUMNS)
    keepers = _known_goalkeepers(goalkeeper_ids, events["player_id"], provider="gradientsports")

    total_events_input = len(events)

    # PR-S23 / silly-kicks 3.0.1: validator re-enabled after TF-22 detector
    # hardening. Gradient Sports events ship PER_PERIOD_ABSOLUTE; the detector now
    # correctly defers (convention=None) on sparse-shot matches rather than
    # false-positiving ABSOLUTE_FRAME_HOME_RIGHT. ball_x is centered (-52.5
    # to +52.5); shift to 0-105 frame for the detector's high-x/low-x logic.
    if "ball_x" in events.columns and "team_id" in events.columns and "period_id" in events.columns:
        _detector_input = events.assign(
            _sk_ball_x_shifted=events["ball_x"].astype("float64") + 52.5,
            _sk_is_shot=(events["possession_event_type"].fillna("") == "SH"),
        )
        validate_input_convention(
            _detector_input,
            declared=PER_PERIOD_ABSOLUTE,
            match_col="game_id",
            x_col="_sk_ball_x_shifted",
            team_col="team_id",
            period_col="period_id",
            is_shot_col="_sk_is_shot",
            x_max=spadlconfig.field_length,
        )

    events = _split_shootout(events)

    # ------------------------------------------------------------------
    # Per-period direction lookup (ET fallback validation)
    # ------------------------------------------------------------------
    direction.require_et_direction(
        events["period_id"], home_team_start_left_extratime, source="gradientsports convert_to_actions"
    )
    home_attacks_right_per_period = direction.home_attacks_right_per_period(
        home_team_start_left=home_team_start_left,
        home_team_start_left_extratime=home_team_start_left_extratime,
    )

    # ------------------------------------------------------------------
    # Exclusion filtering — drop rows whose
    # (game_event_type, possession_event_type) pair is in the documented
    # excluded set; tally counts for the ConversionReport.
    # ------------------------------------------------------------------
    # The kickoff anchors are read before the exclusion filter drops the kickoff rows (ADR-133).
    period_anchors = _period_anchors(events)
    ge_arr_full = events["game_event_type"].fillna("").to_numpy()
    pe_arr_full = events["possession_event_type"].fillna("").to_numpy()

    # Excluded game_event_types: structural / metadata events with no SPADL
    # counterpart. Includes OFF (player-off-field), ON (player-on-field), G
    # (game-marker — null actor), and the four kickoff variants (each period's
    # restart). Empirically validated against the full WC 2022 dataset.
    excluded_ge_types = {
        "OUT",
        "SUB",
        "FIRSTKICKOFF",
        "SECONDKICKOFF",
        "THIRDKICKOFF",
        "FOURTHKICKOFF",
        "END",
        "OFF",
        "ON",
        "G",
    }
    # Excluded (game_event_type, possession_event_type) pairs:
    # - ("OTB", "IT"): ball-receipt (analog of StatsBomb "Ball Receipt*"), but for the receipts that
    #                  _touch_actions makes an action of a keeper.
    # - ("OTB", ""):   initialNonEvent markers — OTB rows with empty PE
    #                  carry initialNonEvent=true and have no SPADL semantics.
    excluded_pair_keys = {("OTB", "IT"), ("OTB", "")}

    is_excluded_ge = np.isin(ge_arr_full, list(excluded_ge_types))
    is_excluded_pair = np.zeros(len(events), dtype=bool)
    for ge_, pe_ in excluded_pair_keys:
        is_excluded_pair |= (ge_arr_full == ge_) & (pe_arr_full == pe_)
    is_excluded = is_excluded_ge | is_excluded_pair

    excluded_counts: Counter = Counter()
    for ge_t in ge_arr_full[is_excluded_ge]:
        excluded_counts[str(ge_t)] += 1
    # Component 4 (ADR-0NN): exclude voided ("annulled") events — possessionEvents.nonEvent == True
    # (play called back for a foul/advantage/offside; disallowed goals). Optional column: when absent,
    # an OBSERVABLE no-op (warn + omit the report key) so an under-equipped caller is not silently left
    # emitting voided events (incl. phantom goals) — the silent-undercount failure mode this guards.
    if "nonEvent" in events.columns:
        # Robust bool coercion (NOT .astype(bool) — that maps the string "false" to True and would
        # INVERT the exclusion, dropping real events and keeping voided ones). Only true-ish counts.
        _ne = events["nonEvent"]
        if _ne.dtype == bool:
            is_nonevent = _ne.fillna(False).to_numpy()
        else:

            def _truthy(v: object) -> bool:
                # Handles Python AND numpy bool (np.True_), strings, None/NaN. Avoids the `v is True`
                # trap (False for np.True_) and the `.astype(bool)` trap ("false" -> True).
                if isinstance(v, str):
                    return v.strip().lower() == "true"
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    return False
                return bool(v)

            is_nonevent = _ne.map(_truthy).fillna(False).astype(bool).to_numpy()
        excluded_counts["nonEvent"] = int((is_nonevent & ~is_excluded).sum())
        is_excluded = is_excluded | is_nonevent
    else:
        is_nonevent = np.zeros(len(events), dtype=bool)
        warnings.warn(
            "gradientsports: 'nonEvent' column not supplied — voided events (annulled plays, "
            "including disallowed goals) are NOT excluded. Map possessionEvents.nonEvent into the "
            "converter input to enable Component-4 exclusion.",
            UserWarning,
            stacklevel=2,
        )
        # excluded_counts intentionally has NO 'nonEvent' key here: "not checked" != "0 voided".

    touch_type, touch_result = _touch_actions(events, is_nonevent, keepers)
    events = events.assign(__touch_type__=touch_type, __touch_result__=touch_result)
    is_excluded &= touch_type == ""
    for ge_, pe_ in excluded_pair_keys:
        n = int((is_excluded & (ge_arr_full == ge_) & (pe_arr_full == pe_)).sum())
        if n > 0:
            excluded_counts[f"{ge_}+{pe_}"] = n

    events = events.loc[~is_excluded].reset_index(drop=True)

    # Empty-input fast path (after exclusion): empty schema-compliant output.
    if len(events) == 0:
        actions = pd.DataFrame({col: [] for col in GRADIENTSPORTS_SPADL_COLUMNS.keys()})
        for col in (
            "tackle_winner_player_id",
            "tackle_winner_team_id",
            "tackle_loser_player_id",
            "tackle_loser_team_id",
        ):
            actions[col] = pd.array([], dtype="Int64")
        for col in preserve_native or ():
            actions[col] = events[col].reset_index(drop=True)  # empty, with the input dtype
        actions = _finalize_output(actions, schema=GRADIENTSPORTS_SPADL_COLUMNS, extra_columns=preserve_native)
        report = ConversionReport(
            provider="gradientsports",
            total_events=total_events_input,
            total_actions=0,
            mapped_counts={},
            excluded_counts=dict(excluded_counts),
            unrecognized_counts={},
        )
        return actions, report

    # ------------------------------------------------------------------
    # Chronological-action_id invariant (top sort). The time is computed FIRST, then the post-exclusion events
    # are sorted into (game_id, period_id, time_seconds) order at the TOP -- before ANY positional /
    # .shift()-based derivation (_derive_end_coordinates, the foul/cross-goal synthesis __order__, action_id
    # assignment). Everything below is built 1:1 from this frame, so action_id becomes chronological and the
    # synthesis masks (computed from `events`, applied to `actions` positionally) stay aligned. See
    # sort_actions_chronologically in .base.
    #
    # time_seconds is the possession event's own time since its period's kickoff (ADR-133). It replaces
    # the whole-second startGameClock, which timed each action from the start of its on-ball sequence (a median
    # 1.29 s before the possession event on the native converted actions of the 64 WC2022 matches) and was null
    # on the dedicated FOUL events. Every event carries eventTime, so the former start_time-ordered foul imputation
    # (Option D; spec 2026-08-20-chronological-action-id-invariant 2b, ADR-065) no longer reaches any output and
    # is removed. The tiebreak (start_time, possession_event_id, event_id) makes the order a pure function of
    # content (ADR-065).
    events = events.copy()
    events["time_seconds"] = _event_clock_time_seconds(events, period_anchors)
    events = sort_actions_chronologically(events, tiebreak=_TIEBREAK)

    # ------------------------------------------------------------------
    # Dispatch (type_id, result_id, bodypart_id)
    # ------------------------------------------------------------------
    type_id_arr, result_id_arr = _dispatch_actiontype_resultid(events)
    bodypart_id_arr = _dispatch_bodypart(events["body_type"])

    # ------------------------------------------------------------------
    # Block-detection masks (TF-51 prereq). Computed from the post-exclusion
    # `events` (1:1 index-aligned with the dict rows below). GS encodes a block
    # as a "B" outcome; the flags are True/False on shot / open-play-cross rows,
    # pd.NA elsewhere (see _blocked_flag).
    # ------------------------------------------------------------------
    _pe = events["possession_event_type"].fillna("").to_numpy()
    _sp = events["set_piece_type"].fillna("").to_numpy()
    _shot_outcome = events["shot_outcome_type"].fillna("").to_numpy()
    _cross_outcome = events["cross_outcome_type"].fillna("").to_numpy()
    _n_ev = len(events)
    # Open-play cross = a CR possession-event that is NOT a set-piece delivery.
    # "F" (freekick_crossed) and "C" (corner_crossed) are the same set_piece_type
    # codes the cross dispatch branches on at gradientsports.py:193-195; those
    # dispatch OUT of the open-play `cross` type, so their block signal stays
    # pd.NA (spec BD-3).
    _setpiece_cross_codes = ("F", "C")
    _open_play_cross = (_pe == "CR") & ~np.isin(_sp, _setpiece_cross_codes)

    # ------------------------------------------------------------------
    # Coordinate translation (centered → SPADL bottom-left meters)
    # ------------------------------------------------------------------
    actions = pd.DataFrame(
        {
            "game_id": events["game_id"].astype("int64").values,
            "original_event_id": events["event_id"].astype("object").values,
            "action_id": np.arange(len(events), dtype="int64"),
            "period_id": float_values(events["period_id"]),
            "time_seconds": events["time_seconds"].astype("float64").values,
            # team_id / player_id mirror the canonical gameEvents actor as nullable
            # Int64 (NaN where the actor is absent — the null-actor duel/foul events).
            # NEVER a sentinel 0: see _resolve_team_ids + ADR-001. team_id self-heals
            # from the canonical player's same-match team where resolvable.
            "team_id": _resolve_team_ids(events),
            "player_id": events["player_id"].astype("Int64").reset_index(drop=True).array,
            "start_x": (events["ball_x"].astype("float64") + 52.5).values,
            "start_y": (events["ball_y"].astype("float64") + 34.0).values,
            "end_x": (events["ball_x"].astype("float64") + 52.5).values,
            "end_y": (events["ball_y"].astype("float64") + 34.0).values,
            "type_id": type_id_arr,
            "result_id": result_id_arr,
            "bodypart_id": bodypart_id_arr,
            "tackle_winner_player_id": pd.array([pd.NA] * len(events), dtype="Int64"),
            "tackle_winner_team_id": pd.array([pd.NA] * len(events), dtype="Int64"),
            "tackle_loser_player_id": pd.array([pd.NA] * len(events), dtype="Int64"),
            "tackle_loser_team_id": pd.array([pd.NA] * len(events), dtype="Int64"),
            # Provenance (ADR-018): True on converter-INJECTED rows (synthesized fouls + cross-goal
            # shots) that share their parent's original_event_id. A row of the provider is False, also
            # where two of them share one id (a game event can hold several possession events).
            "is_synthetic": np.zeros(len(events), dtype=bool),
            # Block-detection flags (TF-51 prereq): True/False on shot / open-play-cross rows where
            # GS encodes a block ("B" outcome), pd.NA elsewhere. Synthesized rows are reset to pd.NA
            # after the synthesis concat below.
            "shot_blocked": _blocked_flag(_n_ev, applicable=(_pe == "SH"), blocked=(_shot_outcome == "B")),
            "cross_blocked": _blocked_flag(_n_ev, applicable=_open_play_cross, blocked=(_cross_outcome == "B")),
            "cross_native": _blocked_flag(_n_ev),
            "__touch_type__": events["__touch_type__"].array,
            "__touch_result__": events["__touch_result__"].array,
        }
    )

    # preserve_native: carry the caller's input columns 1:1 onto the actions BEFORE the foul / cross-goal
    # synthesis below, which copies parent rows, so a synthesized row carries its parent event's values.
    for col in preserve_native or ():
        actions[col] = events[col].array  # the array itself: an extension dtype (Int64, string) stays as it is

    # ------------------------------------------------------------------
    # Tackle winner/loser passthrough (ADR-001)
    # ------------------------------------------------------------------
    is_tackle = np.asarray(
        events["possession_event_type"].fillna("") == "CH",
        dtype=bool,
    )
    if is_tackle.any():
        # Restrict every right-hand-side array to the tackle rows so the
        # length matches the .loc[mask, ...] left-hand side exactly.
        tackle_events = events.loc[is_tackle]
        winner_pid = tackle_events["challenge_winner_player_id"].astype("Int64")
        winner_tid = tackle_events["challenge_winner_team_id"].astype("Int64")
        challenger_pid = tackle_events["challenger_player_id"].astype("Int64")
        challenger_tid = tackle_events["challenger_team_id"].astype("Int64")
        event_pid = tackle_events["player_id"].astype("Int64")
        event_tid = tackle_events["team_id"].astype("Int64")

        challenger_won = np.asarray((winner_pid == challenger_pid).fillna(False), dtype=bool)
        loser_pid = pd.array(  # type: ignore[reportCallIssue]
            np.where(challenger_won, event_pid.to_numpy(), challenger_pid.to_numpy()),
            dtype="Int64",
        )
        loser_tid = pd.array(  # type: ignore[reportCallIssue]
            np.where(challenger_won, event_tid.to_numpy(), challenger_tid.to_numpy()),
            dtype="Int64",
        )

        tackle_mask = pd.Series(is_tackle, index=actions.index)
        actions.loc[tackle_mask, "tackle_winner_player_id"] = winner_pid.to_numpy()
        actions.loc[tackle_mask, "tackle_winner_team_id"] = winner_tid.to_numpy()
        actions.loc[tackle_mask, "tackle_loser_player_id"] = loser_pid
        actions.loc[tackle_mask, "tackle_loser_team_id"] = loser_tid

    # ------------------------------------------------------------------
    # Derive end_x/end_y from next-action start for pass-class types.
    # Must run BEFORE foul synthesis: synthesized foul rows interleave
    # via 0.5-offset sort key and would intercept the shift(-1) chain.
    #
    # PR-S116: GS OTB/BC carries map to SPADL dribble with a placeholder end
    # (this converter initializes end=start for every event and never runs
    # _add_dribbles), so dribbles join the derive set GS-LOCALLY via
    # extra_type_ids. The shared _DERIVE_END_TYPE_IDS is unchanged on purpose:
    # its placeholder guard cannot distinguish statsbomb's ~11% genuine
    # stationary carries from placeholders.
    # ------------------------------------------------------------------
    actions = _derive_end_coordinates(actions, extra_type_ids=frozenset({spadlconfig.actiontype_id["dribble"]}))

    # ------------------------------------------------------------------
    # Foul row handling (two paths, depending on parent dispatch result)
    #
    # Gradient Sports places foul info in a per-event ``fouls`` dict that may co-occur with:
    #   - A real possession event (e.g. PA / CR / SH with a foul committed
    #     during it) -- we synthesize an ADDITIONAL foul row alongside the
    #     parent action.
    #   - A dedicated FOUL gameEventType (possessionEventType="FO") -- the
    #     parent dispatched to non_action because no PA/CR/SH/etc. row matches.
    #     We convert IN-PLACE so the foul is the canonical action row (avoids
    #     phantom non_action rows in the output).
    #
    # The dispatch table doesn't know about the inline foul info; this block
    # is the single source of truth for foul-row creation.
    # ------------------------------------------------------------------
    foul_mask = np.asarray(events["foul_type"].notna(), dtype=bool)
    non_action_id = spadlconfig.actiontype_id["non_action"]
    foul_id = spadlconfig.actiontype_id["foul"]

    # Pre-compute card-result vector once, indexed per event row.
    foul_outcome_full = events["final_foul_outcome_type"].fillna("").to_numpy()
    is_yellow_full = np.asarray(
        pd.Series(foul_outcome_full).str.startswith(("Y", "2Y")).fillna(False),
        dtype=bool,
    )
    is_red_full = np.asarray(
        pd.Series(foul_outcome_full).str.startswith(("R", "SR")).fillna(False),
        dtype=bool,
    )
    foul_result_full = np.where(
        is_yellow_full,
        spadlconfig.result_id["yellow_card"],
        np.where(is_red_full, spadlconfig.result_id["red_card"], spadlconfig.result_id["success"]),
    ).astype("int64")

    in_place_mask = foul_mask & (actions["type_id"].to_numpy() == non_action_id)
    synth_mask = foul_mask & ~in_place_mask

    # Convert in-place: dedicated FOUL events become the canonical foul row.
    if in_place_mask.any():
        actions.loc[in_place_mask, "type_id"] = foul_id
        actions.loc[in_place_mask, "result_id"] = foul_result_full[in_place_mask]
        actions.loc[in_place_mask, "bodypart_id"] = spadlconfig.bodypart_id["foot"]

    # ---- Combined synthesis: foul rows (.5) + cross-goal shot rows (.4) -> one insert + renumber ----
    # Invariant (round-2 #4): the synthesis masks are computed on `events` and applied to `actions`
    # positionally, so they MUST still be 1:1 + index-aligned here (exclusion reset_index'd events;
    # actions built 1:1; _derive_end_coordinates is in-place). Fail loud if a future row-op breaks it.
    if len(actions) != len(events):  # internal invariant — actions built 1:1 with post-exclusion events
        raise RuntimeError(
            f"gradientsports synthesis precondition violated: {len(actions)} actions != {len(events)} events"
        )

    synth_parts: list[pd.DataFrame] = []
    _base_order = np.arange(len(actions), dtype="float64")
    actions["__order__"] = _base_order

    # Foul rows: parent already dispatched to a real action (synthesize an ADDITIONAL foul row).
    if synth_mask.any():
        foul_rows = _reset_synthetic_end(actions.loc[synth_mask])
        foul_rows["type_id"] = foul_id
        foul_rows["result_id"] = foul_result_full[synth_mask]
        foul_rows["bodypart_id"] = spadlconfig.bodypart_id["foot"]
        foul_rows["is_synthetic"] = True
        foul_rows["__order__"] = _base_order[synth_mask] + 0.5
        synth_parts.append(foul_rows)

    # Component 2 (ADR-0NN): cross-goal -> keep the cross, synthesize a shot by the crosser. SPADL
    # records a normal goal only as shot+success, so a direct cross-goal must register as a shot.
    # (`events` is still 1:1 with `actions`; recompute the CR mask from the post-exclusion events,
    # NOT the stale pre-exclusion pe_arr_full.)
    cg_mask = (events["possession_event_type"].fillna("").to_numpy() == "CR") & (
        events["shot_outcome_type"].fillna("").to_numpy() == "G"
    )
    if cg_mask.any():
        sp_cg = events["set_piece_type"].fillna("").to_numpy()[cg_mask]
        cg_type = np.select(
            [sp_cg == "F", sp_cg == "P"],
            [spadlconfig.actiontype_id["shot_freekick"], spadlconfig.actiontype_id["shot_penalty"]],
            default=spadlconfig.actiontype_id["shot"],
        ).astype("int64")
        shot_rows = _reset_synthetic_end(actions.loc[cg_mask])
        shot_rows["type_id"] = cg_type
        shot_rows["result_id"] = spadlconfig.result_id["success"]
        shot_rows["is_synthetic"] = True
        shot_rows["__order__"] = _base_order[cg_mask] + 0.4  # before a same-parent foul (.5)
        synth_parts.append(shot_rows)

    if synth_parts:
        actions = pd.concat([actions, *synth_parts], ignore_index=True)
        actions = actions.sort_values("__order__").reset_index(drop=True)
        actions["action_id"] = np.arange(len(actions), dtype="int64")
    actions = actions.drop(columns="__order__")

    # Synthesized rows are .copy()'d from their parents, so they inherit the parent's
    # block flag — but they are converter-injected, NOT real block observations. Reset
    # to pd.NA. No-op when no synthesized rows are present.
    actions.loc[actions["is_synthetic"], ["shot_blocked", "cross_blocked", "cross_native"]] = pd.NA

    # ------------------------------------------------------------------
    # Per-period direction-of-play normalisation. Routed through the canonical
    # to_spadl_ltr dispatcher per ADR-006 (silly-kicks 3.0.0); behaviour
    # preserved exactly because the dispatcher's PER_PERIOD_ABSOLUTE branch
    # uses the same home_attacks_right_per_period mapping computed
    # from metadata flags above.
    # ------------------------------------------------------------------
    actions = to_spadl_ltr(
        actions,
        input_convention=PER_PERIOD_ABSOLUTE,
        home_team_id=home_team_id,
        home_attacks_right_per_period=home_attacks_right_per_period,
    )

    # One delivery rule for every provider (ADR-133): the native CR typing moves to cross_native (synthesized
    # rows keep <NA>); the SPADL type comes from the geometry. GS never calls _add_dribbles, so its carries are
    # native next actions.
    _real = ~actions["is_synthetic"].to_numpy(dtype=bool)
    _flag = _native_cross_flag(actions["type_id"])
    _flag[~_real] = pd.NA
    actions["cross_native"] = _flag
    actions = classify_deliveries(actions)

    # ------------------------------------------------------------------
    # Component 1 own-goal geometry tripwire (post-LTR). SPADL-LTR puts the acting team attacking
    # toward high-x, so a true own goal's ball sits in its OWN half (start_x < field_length/2). An
    # RE+G owngoal in the attacking half is a likely rebound-GOAL or feed anomaly -> WARN + revert to
    # the rebound of its player (_touch_actions). Converts the n=3 rule into a self-policing one
    # (the owner-gated e2e validates the inequality on the 3 real WC2022 own goals). See ADR-0NN.
    # ------------------------------------------------------------------
    _og = (actions["result_id"] == spadlconfig.result_id["owngoal"]).to_numpy()
    if _og.any():
        _bad = _og & (actions["start_x"].to_numpy() >= spadlconfig.field_length / 2.0)
        if _bad.any():
            _type, _result = actions.loc[_bad, "__touch_type__"], actions.loc[_bad, "__touch_result__"]
            warnings.warn(
                f"gradientsports: {int(_bad.sum())} RE+G own-goal(s) with the ball in the acting "
                "team's attacking half (start_x >= field_length/2) — reverting to "
                f"{', '.join(sorted(set(_type + '/' + _result)))} "
                "(likely a rebound-goal or feed anomaly, not an own goal).",
                UserWarning,
                stacklevel=2,
            )
            actions.loc[_bad, "type_id"] = _type.map(spadlconfig.actiontype_id)
            actions.loc[_bad, "result_id"] = _result.map(spadlconfig.result_id)

    # ``foot`` says that _dispatch_bodypart does not know the code. A keeper action then has ``other``, as the DFL, the
    # Metrica and the StatsBomb converter give it.
    of_a_keeper = [i for name, i in spadlconfig.actiontype_id.items() if name.startswith("keeper_")]
    no_code = actions["type_id"].isin(of_a_keeper) & (actions["bodypart_id"] == spadlconfig.bodypart_id["foot"])
    actions.loc[no_code, "bodypart_id"] = spadlconfig.bodypart_id["other"]

    # ------------------------------------------------------------------
    # Clip coordinates to SPADL pitch bounds [0, 105] x [0, 68].
    # GS source tracking data reports positions slightly outside the
    # field lines (~1.2% of WC2022 actions, max ~5m x / ~8m y overshoot).
    # ------------------------------------------------------------------
    actions["start_x"] = actions["start_x"].clip(0, spadlconfig.field_length)
    actions["start_y"] = actions["start_y"].clip(0, spadlconfig.field_width)
    actions["end_x"] = actions["end_x"].clip(0, spadlconfig.field_length)
    actions["end_y"] = actions["end_y"].clip(0, spadlconfig.field_width)

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    actions = _finalize_output(
        actions,
        schema=GRADIENTSPORTS_SPADL_COLUMNS,
        extra_columns=preserve_native,
    )

    # ------------------------------------------------------------------
    # ConversionReport: mapped_counts uses SPADL action-type names;
    # unrecognized_counts surfaces (ge, pe) pairs that mapped to non_action.
    # ------------------------------------------------------------------
    id_to_name = {i: name for i, name in enumerate(spadlconfig.actiontypes)}
    mapped_counts: Counter = Counter()
    for tid in actions["type_id"].to_numpy():
        name = id_to_name.get(int(tid), "non_action")
        if name == "non_action":
            continue
        mapped_counts[name] += 1

    # Unrecognized-counts: any (ge, pe) pair that landed in non_action AND
    # was not already absorbed by foul-row handling (in-place conversion or
    # synthesis). Computed from the dispatch result + foul_mask, not from a
    # post-synthesis lookup -- gameEventId is not row-unique (multiple
    # rows can share a gameEventId when a high-level event has nested
    # possession events), so a lookup-based approach yields cross-talk.
    unrecognized_counts: Counter = Counter()
    unrecognized_mask = (type_id_arr == non_action_id) & ~foul_mask
    if unrecognized_mask.any():
        ge_filtered = events["game_event_type"].fillna("").to_numpy()
        pe_filtered = events["possession_event_type"].fillna("").to_numpy()
        for ge_v, pe_v in zip(
            ge_filtered[unrecognized_mask],
            pe_filtered[unrecognized_mask],
            strict=True,
        ):
            unrecognized_counts[f"{ge_v}+{pe_v}"] += 1

    report = ConversionReport(
        provider="gradientsports",
        total_events=total_events_input,
        total_actions=len(actions),
        mapped_counts=dict(mapped_counts),
        excluded_counts=dict(excluded_counts),
        unrecognized_counts=dict(unrecognized_counts),
    )
    return actions, report
