"""Deterministic generator for the Gradient Sports synthetic match fixture.

Produces ``synthetic_match.json`` covering every dispatch row from
``silly_kicks/spadl/gradientsports.py`` with >=2x redundancy, plus exclusion / set-piece
/ result / body-part / tackle-winner / foul / card variations needed to
exercise the full converter contract, the three ADR-018 goal-capture events (see
:func:`_hand_authored`), and an input-convention block that lets the ADR-006 detector
CLASSIFY rather than defer (see the comment at that block).

Run:
    uv run python tests/datasets/gradientsports/_generate_synthetic_match.py

The resulting JSON is committed and is the canonical test artifact. This generator is a
maintainer-time tool and is not invoked BY pytest -- but
``test_gradientsports.py::test_the_generator_reproduces_the_committed_fixture`` imports
``build_match()`` and asserts its serialization equals the committed file. That gate exists
because its absence let the two drift for a full release cycle: the generator emitted 51
events against a committed 54, so regenerating would have silently deleted the own goal and
the cross-goal a live test asserts. **Never hand-edit the JSON -- change the generator and
re-run it.**
"""

from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import NamedTuple

# Two synthetic teams. Player IDs 1-11 home, 12-22 away.
HOME_TEAM_ID = 100
AWAY_TEAM_ID = 200
HOME_TEAM_NAME = "Synthetic FC"
AWAY_TEAM_NAME = "Test United"

OUTPUT_PATH = Path(__file__).parent / "synthetic_match.json"

#: A possession event happens after its game event (the on-ball sequence) starts: raw GS ``eventTime`` lies after
#: ``startTime`` (ADR-133, the native-timing memo; 1.5 s here is a round illustrative lead). The converter times
#: an action from ``eventTime`` (ADR-133), so the fixture must keep the two apart. Game events without a possession
#: event (kickoffs, OUT, SUB, END, markers) keep ``startTime == eventTime``: the kickoff ``startTime`` is the
#: period's clock anchor, so every converted time stays ``time_s`` since kickoff. ``startGameClock`` is not read.
SEQUENCE_LEAD_S = 1.5


def _ge_envelope(ge_type, *, period, time_s, team_id, player_id, set_piece="O", home_team=True):
    """gameEvents skeleton."""
    return {
        "gameEventType": ge_type,
        "initialNonEvent": False,
        "startGameClock": int(time_s),
        "startFormattedGameClock": f"{int(time_s) // 60:02d}:{int(time_s) % 60:02d}",
        "period": period,
        "videoMissing": False,
        "teamId": team_id,
        "teamName": HOME_TEAM_NAME if home_team else AWAY_TEAM_NAME,
        "homeTeam": home_team,
        "playerId": player_id,
        "playerName": f"Player {player_id}",
        "touches": 1,
        "touchesInBox": 0,
        "setpieceType": set_piece,
        "earlyDistribution": False,
        "videoUrl": None,
        "endType": None,
        "outType": None,
        "subType": None,
        "playerOffId": None,
        "playerOffName": None,
        "playerOffType": None,
        "playerOnId": None,
        "playerOnName": None,
    }


def _empty_pe():
    """possessionEvents skeleton with all qualifier fields null."""
    return {
        "possessionEventType": None,
        "nonEvent": False,
        "gameClock": 0,
        "formattedGameClock": "00:00",
        "eventVideoUrl": None,
        "ballHeightType": None,
        "bodyType": None,
        "highPointType": None,
        "passerPlayerId": None,
        "passerPlayerName": None,
        "passType": None,
        "passOutcomeType": None,
        "crosserPlayerId": None,
        "crosserPlayerName": None,
        "crossType": None,
        "crossZoneType": None,
        "crossOutcomeType": None,
        "targetPlayerId": None,
        "targetPlayerName": None,
        "targetFacingType": None,
        "receiverPlayerId": None,
        "receiverPlayerName": None,
        "receiverFacingType": None,
        "defenderPlayerId": None,
        "defenderPlayerName": None,
        "blockerPlayerId": None,
        "blockerPlayerName": None,
        "deflectorPlayerId": None,
        "deflectorPlayerName": None,
        "failedBlockerPlayerId": None,
        "failedBlockerPlayerName": None,
        "failedBlocker2PlayerId": None,
        "failedBlocker2PlayerName": None,
        "accuracyType": None,
        "incompletionReasonType": None,
        "secondIncompletionReasonType": None,
        "linesBrokenType": None,
        "shooterPlayerId": None,
        "shooterPlayerName": None,
        "bodyMovementType": None,
        "ballMoving": None,
        "shotType": None,
        "shotNatureType": None,
        "shotInitialHeightType": None,
        "shotOutcomeType": None,
        "keeperPlayerId": None,
        "keeperPlayerName": None,
        "saveHeightType": None,
        "saveReboundType": None,
        "keeperTouchType": None,
        "glClearerPlayerId": None,
        "glClearerPlayerName": None,
        "badParry": None,
        "saveable": None,
        "clearerPlayerId": None,
        "clearerPlayerName": None,
        "clearanceOutcomeType": None,
        "carrierPlayerId": None,
        "carrierPlayerName": None,
        "ballCarrierPlayerId": None,
        "ballCarrierPlayerName": None,
        "ballCarryOutcome": None,
        "carryDefenderPlayerId": None,
        "carryDefenderPlayerName": None,
        "carryIntent": None,
        "carrySuccessful": None,
        "carryType": None,
        "challengerPlayerId": None,
        "challengerPlayerName": None,
        "challengeType": None,
        "challengeOutcomeType": None,
        "challengeWinnerPlayerId": None,
        "challengeWinnerPlayerName": None,
        "challengeKeeperPlayerId": None,
        "challengeKeeperPlayerName": None,
        "tackleAttemptType": None,
        "rebounderPlayerId": None,
        "rebounderPlayerName": None,
        "reboundOutcomeType": None,
        "touchPlayerId": None,
        "touchPlayerName": None,
        "touchType": None,
        "touchOutcomeType": None,
        "missedTouchPlayerId": None,
        "missedTouchPlayerName": None,
        "missedTouchType": None,
        "originateType": None,
        "opportunityType": None,
        "trickType": None,
        "createsSpace": None,
        "pressureType": None,
        "pressurePlayerId": None,
        "pressurePlayerName": None,
        "closingDownPlayerId": None,
        "closingDownPlayerName": None,
        "additionalDuelerPlayerId": None,
        "additionalDuelerPlayerName": None,
        "betterOptionPlayerId": None,
        "betterOptionPlayerName": None,
        "betterOptionTime": None,
        "betterOptionType": None,
        "movementPlayerId": None,
        "movementPlayerName": None,
        "positionPlayerId": None,
        "positionPlayerName": None,
        "homeDuelPlayerId": None,
        "homeDuelPlayerName": None,
        "awayDuelPlayerId": None,
        "awayDuelPlayerName": None,
        "dribblerPlayerId": None,
        "dribblerPlayerName": None,
        "dribbleType": None,
    }


def _empty_foul():
    """One per-event ``fouls`` payload — a single dict (NOT a list of dicts).

    Real Gradient Sports event data carries ``fouls`` as a single dict (not a JSON array)
    per event. Synthetic fixture must match this shape so the converter's
    expected JSON reader produces compatible DataFrame columns.
    """
    return {
        "onFieldCulpritPlayerId": None,
        "onFieldCulpritPlayerName": None,
        "finalCulpritPlayerId": None,
        "finalCulpritPlayerName": None,
        "victimPlayerId": None,
        "victimPlayerName": None,
        "foulType": None,
        "onFieldOffenseType": None,
        "finalOffenseType": None,
        "onFieldFoulOutcomeType": None,
        "finalFoulOutcomeType": None,
        "var": None,
        "varReasonType": None,
        "correctDecision": None,
    }


def make_event(
    event_id,
    *,
    ge_type="OTB",
    pe_type=None,
    period=1,
    time_s=10.0,
    team_id=HOME_TEAM_ID,
    player_id: int | None = 1,
    set_piece="O",
    home_team=True,
    ball_x=0.0,
    ball_y=0.0,
    initial_body="R",
    **pe_overrides,
):
    """Build one Gradient Sports event row."""
    pe = _empty_pe()
    if pe_type is not None:
        pe["possessionEventType"] = pe_type
    pe.update(pe_overrides)
    event_time = 200.0 + time_s
    return {
        "gameId": 99999,
        "gameEventId": event_id,
        "possessionEventId": event_id,
        "startTime": event_time - (SEQUENCE_LEAD_S if pe_type is not None else 0.0),
        "endTime": event_time,
        "duration": 0.0,
        "eventTime": event_time,
        "sequence": float(event_id),
        "gameEvents": _ge_envelope(
            ge_type,
            period=period,
            time_s=time_s,
            team_id=team_id,
            player_id=player_id,
            set_piece=set_piece,
            home_team=home_team,
        ),
        "initialTouch": {
            "initialBodyType": initial_body,
            "initialHeightType": "G",
            "facingType": "G",
            "initialTouchType": "S",
            "initialPressureType": "N",
            "initialPressurePlayerId": None,
            "initialPressurePlayerName": None,
        },
        "possessionEvents": pe,
        "fouls": _empty_foul(),
        "grades": [],
        "stadiumMetadata": [],
        "homePlayers": [],
        "awayPlayers": [],
        "ball": [{"visibility": "VISIBLE", "x": ball_x, "y": ball_y, "z": 0.0}],
    }


def _hand_authored(event, *, raw_time):
    """Reproduce the three field-level artifacts of the three ADR-018 goal-capture events.

    Events 52-54 (the RE+G own goal, the CR+G cross-goal, the ``nonEvent`` disallowed shot)
    were appended DIRECTLY to ``synthetic_match.json`` when goal capture landed; this
    generator was never updated. From that day it emitted 51 events against a committed 54,
    and any regeneration silently deleted all three -- including the two that
    ``test_owngoal_crossgoal_captured_disallowed_excluded`` asserts. Nothing in CI ever runs
    the generator, so the drift was invisible.

    Being hand-authored they deviate from :func:`make_event` in three ways (five fields).
    None is read by the converter: ``_load_synthetic_events`` takes only
    ``ball["x"]``/``["y"]`` and ``startGameClock``.

    * ``ball`` carries no ``visibility`` / ``z`` key.
    * ``endTime`` / ``eventTime`` hold the raw clock, not ``200.0 + time_s``; ``startTime`` holds the raw clock
      less :data:`SEQUENCE_LEAD_S` (ADR-133: until then it equalled the raw clock too).
    * ``startFormattedGameClock`` reads ``"00:12"`` at clocks of 1000 / 1100 / 1200 s.

    They are reproduced VERBATIM rather than normalized so that restoring them is provably a
    no-op on the committed bytes. A generator that "improves" the artifact in the same change
    that restores it cannot show which of the two edits moved the file.
    """
    event["startTime"] = raw_time - SEQUENCE_LEAD_S
    event["endTime"] = raw_time
    event["eventTime"] = raw_time
    event["gameEvents"]["startFormattedGameClock"] = "00:12"
    event["ball"] = [{"x": event["ball"][0]["x"], "y": event["ball"][0]["y"]}]
    return event


def build_match():
    """Compose the synthetic match's events list with full dispatch coverage."""
    events: list[dict] = []
    eid = 1

    # Period 1 kickoff (excluded) — also exercises FIRSTKICKOFF count.
    events.append(make_event(eid, ge_type="FIRSTKICKOFF", pe_type=None, period=1, time_s=0.0, ball_x=0.0, ball_y=0.0))
    eid += 1

    # PASS dispatch: open-play / kickoff / FK / corner / throw-in / goal kick.
    for sp, body, outcome, ball in [
        ("O", "R", "C", -10.0),
        ("O", "L", "F", -5.0),
        ("K", "R", "C", 0.0),
        ("F", "R", "C", -25.0),
        ("C", "R", "C", -45.0),
        ("T", "H", "C", -52.0),
        ("G", "R", "C", -50.0),
    ]:
        events.append(
            make_event(
                eid,
                pe_type="PA",
                period=1,
                time_s=10.0 + eid,
                set_piece=sp,
                ball_x=ball,
                ball_y=0.0,
                bodyType=body,
                passOutcomeType=outcome,
            )
        )
        eid += 1

    # CROSS dispatch: open / FK / corner.
    for sp, outcome, ball in [
        ("O", "C", 30.0),
        ("F", "C", -20.0),
        ("C", "F", -45.0),
    ]:
        events.append(
            make_event(
                eid,
                pe_type="CR",
                period=1,
                time_s=20.0 + eid,
                set_piece=sp,
                ball_x=ball,
                ball_y=15.0,
                bodyType="R",
                crossOutcomeType=outcome,
            )
        )
        eid += 1

    # SHOT dispatch: open / FK / penalty + result mapping.
    for sp, outcome, ball in [
        ("O", "G", 40.0),
        ("O", "S", 35.0),
        ("O", "B", 30.0),
        ("O", "W", 38.0),
        ("F", "S", -20.0),
        ("P", "G", 41.0),
        ("O", "O", -10.0),  # own goal
    ]:
        events.append(
            make_event(
                eid,
                pe_type="SH",
                period=1,
                time_s=30.0 + eid,
                set_piece=sp,
                ball_x=ball,
                ball_y=0.0,
                bodyType="R",
                shotOutcomeType=outcome,
            )
        )
        eid += 1

    # CLEARANCE / DRIBBLE / TOUCH-CONTROL.
    events.append(make_event(eid, pe_type="CL", period=1, time_s=50.0, ball_x=-30.0, ball_y=0.0, bodyType="H"))
    eid += 1
    for outcome in ["R", "L"]:
        events.append(
            make_event(
                eid,
                pe_type="BC",
                period=1,
                time_s=51.0 + eid,
                ball_x=10.0,
                ball_y=0.0,
                bodyType="R",
                ballCarryOutcome=outcome,
            )
        )
        eid += 1
    events.append(make_event(eid, pe_type="TC", period=1, time_s=53.0, ball_x=15.0, ball_y=0.0, bodyType="O"))
    eid += 1

    # CHALLENGE: tackle winner = challenger AND tackle winner = carrier.
    events.append(
        make_event(
            eid,
            pe_type="CH",
            period=1,
            time_s=55.0,
            team_id=HOME_TEAM_ID,
            player_id=1,
            ball_x=20.0,
            ball_y=0.0,
            bodyType="R",
            challengerPlayerId=12,
            challengerPlayerName="Player 12",
            challengeWinnerPlayerId=12,
            challengeWinnerPlayerName="Player 12",
        )
    )
    eid += 1
    events.append(
        make_event(
            eid,
            pe_type="CH",
            period=1,
            time_s=56.0,
            team_id=HOME_TEAM_ID,
            player_id=2,
            ball_x=22.0,
            ball_y=0.0,
            bodyType="R",
            challengerPlayerId=13,
            challengerPlayerName="Player 13",
            challengeWinnerPlayerId=2,
            challengeWinnerPlayerName="Player 2",
        )
    )
    eid += 1

    # REBOUND: a save of the keeper. RECEIPT: a pick-up of the keeper, whose first touch is with both hands.
    events.append(
        make_event(
            eid,
            pe_type="RE",
            period=1,
            time_s=60.0,
            team_id=AWAY_TEAM_ID,
            player_id=12,
            home_team=False,
            ball_x=-45.0,
            ball_y=0.0,
            bodyType="O",
            keeperTouchType="P",
        )
    )
    eid += 1
    events.append(
        make_event(
            eid,
            pe_type="IT",
            period=1,
            time_s=61.0,
            team_id=AWAY_TEAM_ID,
            player_id=12,
            home_team=False,
            ball_x=-45.0,
            ball_y=0.0,
            initial_body="TWOHANDS",
        )
    )
    eid += 1

    # FOULS: yellow card + red card.
    e = make_event(
        eid,
        pe_type="PA",
        period=1,
        time_s=65.0,
        ball_x=0.0,
        ball_y=0.0,
        bodyType="R",
        passOutcomeType="C",
    )
    e["fouls"] = {
        **_empty_foul(),
        "foulType": "STANDARD",
        "onFieldCulpritPlayerId": 12,
        "onFieldCulpritPlayerName": "Player 12",
        "victimPlayerId": 1,
        "victimPlayerName": "Player 1",
        "finalFoulOutcomeType": "Y",
    }
    events.append(e)
    eid += 1

    e = make_event(
        eid,
        pe_type="PA",
        period=1,
        time_s=66.0,
        ball_x=10.0,
        ball_y=0.0,
        bodyType="R",
        passOutcomeType="C",
    )
    e["fouls"] = {
        **_empty_foul(),
        "foulType": "STANDARD",
        "finalFoulOutcomeType": "R",
    }
    events.append(e)
    eid += 1

    # DEDICATED FOUL EVENT: gameEventType="FOUL" with possessionEventType="FO"
    # plus populated fouls dict. Real Gradient Sports data uses these for some standalone
    # fouls (vs inline fouls on PA/CR/etc rows above). Converter handles
    # via in-place foul-row conversion.
    # Real GS data has NULL startGameClock on all 28 dedicated FOUL events
    # across 13/64 WC2022 matches — the converter must impute time_seconds.
    e = make_event(
        eid,
        ge_type="FOUL",
        pe_type="FO",
        period=1,
        time_s=67.0,
        ball_x=20.0,
        ball_y=0.0,
        bodyType="R",
    )
    e["gameEvents"]["startGameClock"] = None
    e["fouls"] = {
        **_empty_foul(),
        "foulType": "I",
        "onFieldCulpritPlayerId": 13,
        "onFieldCulpritPlayerName": "Player 13",
        "finalFoulOutcomeType": "Y",
    }
    events.append(e)
    eid += 1

    # EXCLUDED: ball out of play, sub, OTB+IT (initial touch / ball receipt),
    # OFF / ON (player-off / player-on substitution metadata),
    # G (game marker), OTB+empty (initialNonEvent markers).
    events.append(make_event(eid, ge_type="OUT", pe_type=None, period=1, time_s=70.0, ball_x=-52.0, ball_y=20.0))
    eid += 1
    events.append(make_event(eid, ge_type="SUB", pe_type=None, period=1, time_s=72.0))
    eid += 1
    events.append(
        make_event(
            eid,
            ge_type="OTB",
            pe_type="IT",
            period=1,
            time_s=73.0,
            ball_x=10.0,
            ball_y=0.0,
        )
    )
    eid += 1
    events.append(make_event(eid, ge_type="OFF", pe_type=None, period=1, time_s=74.0))
    eid += 1
    events.append(make_event(eid, ge_type="ON", pe_type=None, period=1, time_s=74.5))
    eid += 1
    events.append(make_event(eid, ge_type="G", pe_type=None, period=1, time_s=75.0))
    eid += 1
    # OTB with no possession-event (initialNonEvent marker)
    events.append(make_event(eid, ge_type="OTB", pe_type=None, period=1, time_s=75.5))
    eid += 1

    # PERIOD 2: kickoff + small dispatch sample to exercise the cross-period flip.
    events.append(make_event(eid, ge_type="SECONDKICKOFF", pe_type=None, period=2, time_s=0.0, ball_x=0.0, ball_y=0.0))
    eid += 1
    for sp, body, outcome, ball in [
        ("O", "R", "C", 10.0),
        ("O", "L", "F", -5.0),
    ]:
        events.append(
            make_event(
                eid,
                pe_type="PA",
                period=2,
                time_s=10.0 + eid,
                set_piece=sp,
                ball_x=ball,
                ball_y=0.0,
                bodyType=body,
                passOutcomeType=outcome,
            )
        )
        eid += 1
    events.append(
        make_event(
            eid,
            pe_type="SH",
            period=2,
            time_s=30.0,
            set_piece="O",
            ball_x=42.0,
            ball_y=0.0,
            bodyType="R",
            shotOutcomeType="G",
        )
    )
    eid += 1

    # PERIOD 3 / 4 (ET): kickoff markers ensure both excluded vocab paths are
    # exercised (THIRDKICKOFF / FOURTHKICKOFF). One PA per period is enough
    # to exercise the per-period direction flip in ET, given matching
    # home_team_start_left_extratime is supplied at convert time.
    events.append(make_event(eid, ge_type="THIRDKICKOFF", pe_type=None, period=3, time_s=0.0))
    eid += 1
    events.append(
        make_event(
            eid,
            pe_type="PA",
            period=3,
            time_s=5.0,
            set_piece="O",
            ball_x=0.0,
            ball_y=0.0,
            bodyType="R",
            passOutcomeType="C",
        )
    )
    eid += 1
    events.append(make_event(eid, ge_type="FOURTHKICKOFF", pe_type=None, period=4, time_s=0.0))
    eid += 1
    events.append(
        make_event(
            eid,
            pe_type="PA",
            period=4,
            time_s=5.0,
            set_piece="O",
            ball_x=0.0,
            ball_y=0.0,
            bodyType="R",
            passOutcomeType="C",
        )
    )
    eid += 1

    # OUT-OF-BOUNDS COORDINATES: real WC 2022 has ~1.2% actions with
    # ball positions slightly outside the pitch lines (throw-ins, GK
    # overruns, tracking noise). Max overshoot: ~5m x, ~8m y.
    # Centered coords: ball_x=57.5 → SPADL 110.0 (OOB high x by 5m);
    #                  ball_y=44.0 → SPADL 78.0 (OOB high y by 10m);
    #                  ball_x=-58.0 → SPADL -5.5 (OOB low x by 5.5m);
    #                  ball_y=-42.0 → SPADL -8.0 (OOB low y by 8m).
    # Pass with OOB high x (throw-in area near attacking goal line)
    events.append(
        make_event(
            eid,
            pe_type="PA",
            period=2,
            time_s=40.0,
            set_piece="T",
            ball_x=57.5,
            ball_y=0.0,
            bodyType="R",
            passOutcomeType="C",
        )
    )
    eid += 1
    # Cross with OOB high y (sideline overshoot)
    events.append(
        make_event(
            eid,
            pe_type="CR",
            period=2,
            time_s=42.0,
            ball_x=30.0,
            ball_y=44.0,
            bodyType="R",
            crossOutcomeType="C",
        )
    )
    eid += 1
    # Clearance with OOB low x and low y
    events.append(
        make_event(
            eid,
            pe_type="CL",
            period=2,
            time_s=44.0,
            ball_x=-58.0,
            ball_y=-42.0,
            bodyType="H",
        )
    )
    eid += 1
    # Pass (away team) with OOB high y — exercises OOB after LTR flip
    events.append(
        make_event(
            eid,
            pe_type="PA",
            period=2,
            time_s=46.0,
            team_id=AWAY_TEAM_ID,
            player_id=12,
            home_team=False,
            ball_x=0.0,
            ball_y=44.0,
            bodyType="R",
            passOutcomeType="C",
        )
    )
    eid += 1

    # NULL-ACTOR EVENTS: real WC 2022 has ~17 events/match with
    # gameEvents.teamId=NULL and gameEvents.playerId=NULL (10 OTB+CH + 7 FOUL+FO).
    # Converter must produce team_id=0, player_id=0 (Int64 fillna sentinel).
    e = make_event(eid, ge_type="OTB", pe_type="CH", period=2, time_s=2680.0, ball_x=5.0, ball_y=2.0)
    e["gameEvents"]["teamId"] = None
    e["gameEvents"]["teamName"] = None
    e["gameEvents"]["homeTeam"] = None
    e["gameEvents"]["playerId"] = None
    e["gameEvents"]["playerName"] = None
    events.append(e)
    eid += 1

    e = make_event(eid, ge_type="FOUL", pe_type="FO", period=2, time_s=2690.0, ball_x=-10.0, ball_y=5.0)
    e["gameEvents"]["teamId"] = None
    e["gameEvents"]["teamName"] = None
    e["gameEvents"]["homeTeam"] = None
    e["gameEvents"]["playerId"] = None
    e["gameEvents"]["playerName"] = None
    e["fouls"] = {**_empty_foul(), "foulType": "M"}
    events.append(e)
    eid += 1

    # GOAL CAPTURE (ADR-018): the own goal, the cross-goal, and the DISALLOWED shot.
    # These carry ids 52-54 yet sort BEFORE the id-51 END marker, because they were appended
    # directly to the committed JSON rather than emitted here. See _hand_authored(). They do
    # not consume `eid`.
    events.append(
        _hand_authored(
            make_event(
                52,
                pe_type="RE",
                period=1,
                time_s=1000.0,
                team_id=HOME_TEAM_ID,
                player_id=7,
                ball_x=-45.0,
                ball_y=0.0,
                bodyType="R",
                shotOutcomeType="G",
                rebounderPlayerId=7,
                rebounderPlayerName="OG Scorer",
            ),
            raw_time=1000.0,
        )
    )
    events.append(
        _hand_authored(
            make_event(
                53,
                pe_type="CR",
                period=1,
                time_s=1100.0,
                team_id=HOME_TEAM_ID,
                player_id=11,
                ball_x=45.0,
                ball_y=30.0,
                bodyType="R",
                crosserPlayerId=11,
                crosserPlayerName="Crosser",
                crossOutcomeType="I",
                shotOutcomeType="G",
            ),
            raw_time=1100.0,
        )
    )
    events.append(
        _hand_authored(
            make_event(
                54,
                pe_type="SH",
                period=1,
                time_s=1200.0,
                team_id=HOME_TEAM_ID,
                player_id=9,
                ball_x=40.0,
                ball_y=0.0,
                bodyType="R",
                nonEvent=True,
                shooterPlayerId=9,
                shooterPlayerName="Disallowed Scorer",
                shotOutcomeType="G",
            ),
            raw_time=1200.0,
        )
    )

    # INPUT-CONVENTION BLOCK: give `detect_input_convention` a case it can CLASSIFY.
    #
    # Before this block the fixture had shots from ONE team only (team 100: 8 in P1, 1 in P2),
    # so the detector returned `convention=None, confidence="low"` on the
    # fewer-than-2-reliable-groups clause (`orientation.py:410`) and the converter's
    # `validate_input_convention` guard deferred silently. CI therefore never exercised the
    # guard on this provider at all -- neither its agreement path nor its raise path.
    #
    # Shape, measured over all 64 real GS WC2022 matches (`docs/research/gs_input_convention/`):
    # both teams shoot at OPPOSITE ends within a period and SWAP ends between periods. That is
    # the `per_period_absolute` signature the converter declares at `gradientsports.py:756`
    # (match 10502: team 51 `P1 13.3 LOW -> P2 94.0 HIGH`; team 366 `P1 95.8 HIGH -> P2 9.8 LOW`).
    #
    # Three choices the measurement underdetermines, stated rather than made silently:
    #
    # 1. FIVE shots per group, not ten. Five is `min_shots_per_group_medium`, so the detector
    #    classifies at `confidence="medium"`. That is the representative tier: only 6 of 64 real
    #    matches reach two `high`-reliable (>=10) groups, while 50 of 64 reach two at `medium`.
    #    A fixture pinned at the `high` tier would test a shape the corpus almost never has.
    # 2. APPENDED, not interleaved. `make_event` callers above use the `time_s = X + eid` idiom,
    #    so inserting an event mid-stream silently shifts every later event's game clock. These
    #    carry explicit ids (55-74) and explicit clocks and consume no `eid`, so no existing
    #    event's id, clock or converted action changes.
    # 3. Outcome "S" (saved), never "G". These exist to carry a coordinate distribution, so they
    #    must not add goals -- the goal assertions belong to the three ADR-018 events above.
    #
    # The x spread is deliberate rather than one repeated value: a constant column is the
    # degeneracy that has twice made a gate score noise here (see AGENTS.md on fixture validity).
    conv_eid = 55
    for team_id, player_id, home, period, base_time, side in (
        (HOME_TEAM_ID, 9, True, 1, 1300.0, +1.0),
        (AWAY_TEAM_ID, 20, False, 1, 1400.0, -1.0),
        (HOME_TEAM_ID, 9, True, 2, 1500.0, -1.0),
        (AWAY_TEAM_ID, 20, False, 2, 1600.0, +1.0),
    ):
        for k, spread in enumerate((-3.0, -1.0, 0.0, 1.0, 3.0)):
            events.append(
                make_event(
                    conv_eid,
                    pe_type="SH",
                    period=period,
                    time_s=base_time + 10.0 * k,
                    team_id=team_id,
                    player_id=player_id,
                    home_team=home,
                    set_piece="O",
                    ball_x=side * 45.0 + spread,
                    ball_y=0.0,
                    bodyType="R",
                    shotOutcomeType="S",
                )
            )
            conv_eid += 1

    # INVERSION PAIR (ADR-133). Event 56 (eventTime 1310) starts its on-ball sequence at 1298,
    # before event 55 (eventTime 1300, startTime 1298.5): start order and event order disagree, as on some rows of the
    # real WC2022 feed (ADR-133). A converter that times or sorts by startTime puts 56 first; the right one
    # puts 55 first.
    # Only startTime and the matching startGameClock change, so no event count or converted time moves.
    inverted = next(e for e in events if e["gameEventId"] == 56)
    inverted["startTime"] = 200.0 + 1298.0
    inverted["gameEvents"]["startGameClock"] = 1298
    inverted["gameEvents"]["startFormattedGameClock"] = "21:38"

    # END markers.
    events.append(make_event(eid, ge_type="END", pe_type=None, period=2, time_s=2700.0, ball_x=0.0, ball_y=0.0))
    eid += 1

    return events


# ------------------------------------------------------------------------------ the delivered form (ADR-142)
#
# The tracking delivery of one synthetic match in the form that Gradient Sports delivers it: the metadata JSON, the
# roster JSON, the tracking JSON lines (bz2) and the events JSON. The typed-ingestion tests read it
# (``tests/ingest/gradientsports/``). It holds each held field of each file and the held cases that the adapter
# maps: the four delivery facts on the first record only, a record with no ball, a repeated ``(period, frameNum)``
# record, a jersey held twice in one smoothed list, a raw player absent from the smoothed list, ``speed`` on some
# players only, ESTIMATED visibility, each confidence, the game and possession events that frames carry, and four
# periods: the home team starts left (periods 1, 2) and starts extra time right (periods 3, 4), so the recorded
# positions of periods 2 and 3 are reflected and the adapter must reflect them back. Every value is synthetic.

DELIVERED_DIR = Path(__file__).parent / "delivered"
DELIVERED_GAME_ID = 99998
DELIVERED_FPS = 29.97
#: (period, first frameNum, frames, video time of the first frame in s)
DELIVERED_PERIODS = ((1, 1000, 120, 100.0), (2, 5000, 120, 2900.0), (3, 9000, 100, 6000.0), (4, 9500, 100, 7000.0))
DELIVERED_EVENT_STEP = 2  # one possession event every 2 frames: 60 per half, 50 per extra-time half
DELIVERED_REPEATED_FRAME = (1, 1050)  # written twice; the second copy is moved
_HOME_STARTS_LEFT = True
_HOME_STARTS_LEFT_EXTRA_TIME = False


class Substitution(NamedTuple):
    """A home substitution: jersey ``off`` goes off for jersey ``on`` at the ``k``-th frame of ``period``. The tracking
    keeps the player who went off for ``trail`` frames from that frame. The reader leaves a row within 1 s of the
    change unmarked (``TOLERANCE_US``), so a trail longer than 1 s gives rows marked off the pitch."""

    period: int
    k: int
    off: int
    on: int
    trail: int


class MadeMatch(NamedTuple):
    """One made match in the delivered form: its game id, its folder and its substitution, if any."""

    game_id: int
    directory: Path
    substitution: Substitution | None = None
    hold: int = 1


DELIVERED = MadeMatch(DELIVERED_GAME_ID, DELIVERED_DIR)
#: The second made match: the first one with a substitution whose player stays in the tracking after going off.
SUBSTITUTED = MadeMatch(99997, Path(__file__).parent / "delivered_substitution", Substitution(2, 60, 9, 12, 50), 2)


def _home_attacks_right(period: int) -> bool:
    start_left = _HOME_STARTS_LEFT if period in (1, 2) else _HOME_STARTS_LEFT_EXTRA_TIME
    return start_left if period in (1, 3) else not start_left


def delivered_position(period: int, k: int, side: str, jersey: int) -> tuple[float, float]:
    """The canonical position (home attacks to +x) of a player in the k-th frame of a period."""
    base = -45.0 + 8.0 * jersey if side == "home" else 45.0 - 8.0 * jersey
    return round(base + 0.05 * k + 0.5 * period, 3), round(-30.0 + 5.5 * jersey + (2.0 if side == "away" else 0.0), 3)


def delivered_ball(period: int, k: int) -> tuple[float, float, float]:
    """The canonical ball position in the k-th frame of a period."""
    return round(-20.0 + 0.3 * k, 3), round(10.0 - 0.1 * k, 3), round(0.25 * (k % 4), 3)


def _recorded(xy: tuple[float, float], period: int) -> tuple[float, float]:
    x, y = xy
    return (x, y) if _home_attacks_right(period) else (round(0.0 - x, 3), round(0.0 - y, 3))


def _delivered_metadata(made: MadeMatch) -> list[dict]:
    kit = {"name": "Home", "primaryColor": "#112233", "primaryTextColor": "#ffffff"}
    kit |= {"secondaryColor": "#445566", "secondaryTextColor": "#000000"}
    return [
        {
            "awayTeam": {"id": str(AWAY_TEAM_ID), "name": AWAY_TEAM_NAME, "shortName": "TUN"},
            "awayTeamKit": {**kit, "name": "Away"},
            "competition": {"id": "77", "name": "Synthetic Cup"},
            "date": "2030-06-01T18:00:00",
            "endPeriod1": 104.0,
            "endPeriod2": 2904.0,
            "fps": DELIVERED_FPS,
            "halfPeriod": 900.5,
            "homeTeam": {"id": str(HOME_TEAM_ID), "name": HOME_TEAM_NAME, "shortName": "SFC"},
            "homeTeamKit": kit,
            "homeTeamStartLeft": _HOME_STARTS_LEFT,
            "homeTeamStartLeftExtraTime": _HOME_STARTS_LEFT_EXTRA_TIME,
            "id": str(made.game_id),
            "period1": 0.0666666667,
            "period2": 0.0666666667,
            "season": "2030",
            "stadium": {
                "id": "501",
                "name": "Synthetic Park",
                "pitches": [{"endDate": None, "id": "601", "length": 105.0, "startDate": "2000-01-01", "width": 68.0}],
            },
            "startPeriod1": 100.0,
            "startPeriod2": 2900.0,
            "videoUrl": "https://example.invalid/film_room/synthetic",
            "week": 3,
        }
    ]


def delivered_player_id(side: str, jersey: int) -> int:
    """The roster ``player.id`` of a jersey: 1001-1012 home, 2001-2012 away."""
    return (1000 if side == "home" else 2000) + jersey


def _delivered_roster() -> list[dict]:
    roster = []
    for side, team_id, name in (("home", HOME_TEAM_ID, HOME_TEAM_NAME), ("away", AWAY_TEAM_ID, AWAY_TEAM_NAME)):
        for jersey in range(1, 13):
            roster.append(
                {
                    "player": {"id": str(delivered_player_id(side, jersey)), "nickname": f"{side.title()} {jersey}"},
                    "positionGroupType": "GK"
                    if jersey == 1
                    else ("CB" if jersey < 5 else "CM" if jersey < 9 else "CF"),
                    "shirtNumber": str(jersey),
                    "started": jersey <= 11,
                    "team": {"id": str(team_id), "name": name},
                }
            )
    return roster


def _delivered_event_ids(period: int, n: int) -> tuple[int, int]:
    """The game and possession event ids of the n-th possession event of a period."""
    return 7_000_000 + 1000 * period + n, 8_000_000 + 1000 * period + n


def _on_the_pitch(made: MadeMatch, period: int, k: int, side: str) -> list[int]:
    """The jerseys of a side in the tracking of the k-th frame of a period."""
    s = made.substitution
    if s is None or side == "away" or period < s.period:
        return list(range(1, 12))
    on = period > s.period or k >= s.k
    kept = [j for j in range(1, 12) if j != s.off or (period == s.period and k < s.k + s.trail)]
    return [*kept, s.on] if on else kept


def _made_position(made: MadeMatch, period: int, k: int, side: str, jersey: int) -> tuple[float, float]:
    """The canonical position of a jersey; the player who came on stands one metre beside the place of the one who
    went off."""
    s = made.substitution
    if s is not None and side == "home" and jersey == s.on:
        x, y = delivered_position(period, k, side, s.off)
        return x, round(y + 1.0, 3)
    return delivered_position(period, k, side, jersey)


def _actor_jersey(made: MadeMatch, period: int, n: int) -> int:
    """The jersey of the n-th possession event of a period: 2 to 10 in turn. After a substitution the home player
    who came on acts in place of the one who went off."""
    jersey = 2 + n % 9
    s = made.substitution
    after = s is not None and (period > s.period or (period == s.period and n * DELIVERED_EVENT_STEP >= s.k))
    return s.on if after and s is not None and n % 2 == 0 and jersey == s.off else jersey


def _delivered_frame(made: MadeMatch, period: int, first: int, k: int, video_s: float, *, copy: int = 0) -> dict:
    frame = first + k
    elapsed = round(k / DELIVERED_FPS, 6)
    players = {}
    for side in ("home", "away"):
        raw, smoothed = [], []
        for jersey in _on_the_pitch(made, period, k, side):
            x, y = _recorded(_made_position(made, period, k - k % made.hold, side, jersey), period)
            x = round(x + 0.75 * copy, 3)
            player = {
                "jerseyNum": str(jersey),
                "confidence": ("LOW", "MEDIUM", "HIGH")[(jersey + k) % 3],
                "visibility": "ESTIMATED" if jersey == 11 and k % 10 == 0 else "VISIBLE",
                "x": x,
                "y": y,
            }
            if side == "home" and period == 1 and jersey <= 6:
                player["speed"] = round(1.0 + 0.1 * jersey, 3)
            raw.append(player)
            if not (side == "away" and jersey == 11 and k % 30 == 0):
                smoothed.append(
                    {key: player[key] for key in ("jerseyNum", "confidence", "visibility")}
                    | {"x": round(x + 0.1, 3), "y": y}
                )
            if side == "home" and jersey == 5 and k % 20 == 0:
                smoothed.append({**smoothed[-1], "x": round(x + 0.4, 3)})  # one jersey twice, at another position
        players[side] = (raw, smoothed)
    has_ball = k % 15 != 7
    bx, by, bz = delivered_ball(period, k - k % made.hold)
    bx, by = _recorded((bx, by), period)
    ball = {"visibility": "VISIBLE" if k % 9 else "ESTIMATED", "x": bx, "y": by, "z": bz}
    n, offset = divmod(k, DELIVERED_EVENT_STEP)
    game_event_id, possession_event_id = _delivered_event_ids(period, n)
    start_s = round(video_s + n * DELIVERED_EVENT_STEP / DELIVERED_FPS, 3)
    game_event = {
        "game_id": made.game_id,
        "game_event_type": "FIRSTKICKOFF" if (period, n) == (1, 0) else "OTB",
        "formatted_game_clock": f"{n // 60:02d}:{n % 60:02d}",
        "player_id": str(delivered_player_id("home" if n % 2 == 0 else "away", _actor_jersey(made, period, n))),
        "player_name": f"Player {n}",
        "shirt_number": str(_actor_jersey(made, period, n)),
        "position_group_type": "CM",
        "team_id": str(HOME_TEAM_ID if n % 2 == 0 else AWAY_TEAM_ID),
        "team_name": HOME_TEAM_NAME if n % 2 == 0 else AWAY_TEAM_NAME,
        "start_time": start_s,
        "end_time": round(start_s + 1 / DELIVERED_FPS, 3),
        "duration": round(1 / DELIVERED_FPS, 3),
        "inserted_at": "2030-06-01T20:00:00",
        "updated_at": "2030-06-01T21:00:00",
        "video_url": f"example.invalid/film_room/synthetic/{start_s}",
        "home_team": 1 if n % 2 == 0 else 0,
        "sequence": n + 1,
        "home_ball": n % 2 == 0,
        "start_frame": first + n * DELIVERED_EVENT_STEP,
        "end_frame": first + n * DELIVERED_EVENT_STEP + 1,
    }
    record = {
        "version": "9.9.9" if (period, k, copy) == (1, 0, 0) else None,
        "gameRefId": float(made.game_id) if (period, k, copy) == (1, 0, 0) else None,
        "generatedTime": "2030-06-02T07:00:00.123456Z" if (period, k, copy) == (1, 0, 0) else None,
        "smoothedTime": "2030-06-03T07:00:00.654321Z" if (period, k, copy) == (1, 0, 0) else None,
        "videoTimeMs": round((video_s + elapsed) * 1000, 3),
        "frameNum": frame,
        "period": period,
        "periodElapsedTime": elapsed,
        "periodGameClockTime": round(elapsed + {1: 0, 2: 2700, 3: 5400, 4: 6300}[period], 6),
        "homePlayers": players["home"][0],
        "homePlayersSmoothed": players["home"][1],
        "awayPlayers": players["away"][0],
        "awayPlayersSmoothed": players["away"][1],
        "balls": [ball] if has_ball else [],
        "ballsSmoothed": {**ball, "x": round(bx + 0.05, 3)} if has_ball else None,
        "game_event_id": float(game_event_id),
        "possession_event_id": float(possession_event_id) if offset == 0 else None,
        "game_event": game_event,
        "possession_event": {
            "game_id": made.game_id,
            "game_event_id": game_event_id,
            "possession_event_type": "PA",
            "formatted_game_clock": game_event["formatted_game_clock"],
            "start_time": start_s,
            "inserted_at": "2030-06-01T20:00:01",
            "updated_at": "2030-06-01T21:00:01",
            "start_frame": first + n * DELIVERED_EVENT_STEP,
        }
        if offset == 0
        else None,
    }
    return record


def _delivered_tracking(made: MadeMatch) -> list[dict]:
    records = []
    for period, first, n_frames, video_s in DELIVERED_PERIODS:
        for k in range(n_frames):
            records.append(_delivered_frame(made, period, first, k, video_s))
            if (period, first + k) == DELIVERED_REPEATED_FRAME:
                records.append(_delivered_frame(made, period, first, k, video_s, copy=1))
    return records


def _substitution_event(made: MadeMatch, video_s: float) -> dict:
    """The ``SUB`` game event of a made match, at the video time of its frame."""
    s = made.substitution
    assert s is not None
    event = make_event(
        7_000_000 + 1000 * s.period + 999,
        ge_type="SUB",
        period=s.period,
        time_s=s.k / DELIVERED_FPS,
        team_id=HOME_TEAM_ID,
        player_id=None,
    )
    event["gameEvents"].update(
        playerOffId=delivered_player_id("home", s.off),
        playerOffName=f"Home {s.off}",
        playerOnId=delivered_player_id("home", s.on),
        playerOnName=f"Home {s.on}",
        playerId=None,
        playerName=None,
    )
    event_time = round(video_s + s.k / DELIVERED_FPS, 3)
    event.update(gameId=made.game_id, possessionEventId=None, startTime=event_time, endTime=event_time)
    event.update(eventTime=event_time)
    return event


def _delivered_events(made: MadeMatch) -> list[dict]:
    """The events JSON: one possession event per linked frame, its ball at the frame's ball, as recorded; each
    period opens with its kickoff game event (the period's clock anchor). A substitution follows the event of its
    frame."""
    kickoffs = ("FIRSTKICKOFF", "SECONDKICKOFF", "THIRDKICKOFF", "FOURTHKICKOFF")
    events = []
    for period, _first, n_frames, video_s in DELIVERED_PERIODS:
        for n in range(n_frames // DELIVERED_EVENT_STEP):
            k = n * DELIVERED_EVENT_STEP
            game_event_id, possession_event_id = _delivered_event_ids(period, n)
            bx, by, _ = delivered_ball(period, k)
            bx, by = _recorded((bx, by), period)
            home = n % 2 == 0
            event = make_event(
                game_event_id,
                ge_type=kickoffs[period - 1] if n == 0 else "OTB",
                pe_type="PA",
                period=period,
                time_s=k / DELIVERED_FPS,
                team_id=HOME_TEAM_ID if home else AWAY_TEAM_ID,
                player_id=delivered_player_id("home" if home else "away", _actor_jersey(made, period, n)),
                home_team=home,
                ball_x=bx,
                ball_y=by,
            )
            event_time = round(video_s + k / DELIVERED_FPS, 3)
            event.update(
                gameId=made.game_id,
                possessionEventId=possession_event_id,
                startTime=event_time,
                endTime=event_time,
                eventTime=event_time,
            )
            events.append(event)
            s = made.substitution
            if s is not None and (period, k) == (s.period, s.k):
                events.append(_substitution_event(made, video_s))
    return events


def build_delivered(made: MadeMatch = DELIVERED) -> dict[str, bytes]:
    """The delivered files of a made match, by file name; each is deterministic, byte for byte."""
    stem = f"gradientsports_{made.game_id}"
    lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in _delivered_tracking(made))
    return {
        f"{stem}_metadata.json": (json.dumps(_delivered_metadata(made), indent=2) + "\n").encode("utf-8"),
        f"{stem}_roster.json": (json.dumps(_delivered_roster(), indent=2) + "\n").encode("utf-8"),
        f"{stem}_tracking.jsonl.bz2": bz2.compress(lines.encode("utf-8"), compresslevel=9),
        f"{stem}_events.json": (json.dumps(_delivered_events(made), separators=(",", ":")) + "\n").encode("utf-8"),
    }


def main():
    events = build_match()
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(events, f, indent=2, ensure_ascii=False)
        # The committed artifact ends with a newline; `json.dump` does not write one. Without
        # this the generator's own output differs from its committed file by one byte.
        f.write("\n")
    print(f"Wrote {len(events)} events to {OUTPUT_PATH}")
    for made in (DELIVERED, SUBSTITUTED):
        made.directory.mkdir(exist_ok=True)
        for name, data in build_delivered(made).items():
            (made.directory / name).write_bytes(data)
        print(f"Wrote the delivered form to {made.directory}")


if __name__ == "__main__":
    main()
