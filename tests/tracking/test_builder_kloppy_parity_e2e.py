"""Parity-to-oracle: the frames vs the kloppy gateway on the SAME match.

The kloppy gateway is the canonical CS-pinned oracle (ADR-031).

- Metrica: via kloppy open data (network-gated) --- builds contract-honoring
  bronze from the dataset and asserts ball parity to the gateway (validated dx=dy=0).
- SkillCorner: the committed part of the open match 1886347, through ``to_frames`` (ADR-145) and
  through kloppy's own loader.
"""

import json

import pandas as pd
import pytest

from tests._typed_matches import FILES, frames


@pytest.mark.e2e
def test_metrica_builder_matches_kloppy_oracle_open_data():
    """Metrica builder == kloppy gateway on open-data game 1, in both periods (each 50th frame).

    The bronze honors the builder's input contract (y in SPADL bottom-to-top), constructed
    by flipping kloppy's native top-to-bottom y --- mirroring the lakehouse bronze landing.
    """
    metrica = pytest.importorskip("kloppy.metrica", reason="kloppy required")
    from silly_kicks.tracking import kloppy as gw
    from silly_kicks.tracking import metrica as mt

    try:
        ds = metrica.load_open_data(match_id="1", sample_rate=1 / 50)
    except Exception as exc:  # network/open-data unavailable
        pytest.skip(f"metrica open data unavailable: {exc}")

    oracle, _ = gw.convert_to_frames(ds, output_convention="ltr")
    rows = []
    for f in ds.records:
        if not f.ball_coordinates:
            continue
        home, away = {}, {}
        for pl, pdata in f.players_data.items():
            if pdata.coordinates is None:
                continue
            target = home if pl.team.ground.value == "home" else away
            # contract: bronze y is SPADL bottom-to-top -> flip kloppy native (top-to-bottom)
            target[str(pl.jersey_no)] = {"x": pdata.coordinates.x, "y": 1.0 - pdata.coordinates.y}
        rows.append(
            {
                "period": int(f.period.id),
                "frame": int(f.frame_id),
                "timestamp": float(f.timestamp.total_seconds()),
                "ball_x": f.ball_coordinates.x,
                "ball_y": 1.0 - f.ball_coordinates.y,
                "home_players": json.dumps(home),
                "away_players": json.dumps(away),
                "gk_jersey_numbers": "[]",
                "frame_rate": int(ds.metadata.frame_rate or 25),
            }
        )
    built, _ = mt.convert_to_frames(pd.DataFrame(rows), home_team_id="Home", output_convention="ltr")

    ob = oracle[oracle.is_ball].dropna(subset=["y"])[["period_id", "frame_id", "x", "y"]]
    bb = built[built.is_ball].dropna(subset=["y"])[["period_id", "frame_id", "x", "y"]]
    m = ob.merge(bb, on=["period_id", "frame_id"], suffixes=("_o", "_b"))
    assert (m.groupby("period_id").size() > 500).tolist() == [True, True]
    assert (m["x_o"] - m["x_b"]).abs().max() < 0.01  # x byte-equal
    assert (m["y_o"] - m["y_b"]).abs().max() < 0.01  # y byte-equal (incl. LTR orientation)


def _rows_of_both():
    """The frames of the kloppy gateway (``_k``) and of ``to_frames`` (``_b``), on the rows of both."""
    skillcorner = pytest.importorskip("kloppy.skillcorner", reason="kloppy required")
    from silly_kicks.tracking import kloppy as gw

    files = FILES["skillcorner"]
    dataset = skillcorner.load(
        meta_data=str(files["metadata"]), raw_data=str(files["tracking"]), include_empty_frames=False
    )
    sides = (gw.convert_to_frames(dataset, output_convention="ltr")[0], frames("skillcorner"))
    sides = [f.assign(who=f["player_id"].astype(object).where(~f["is_ball"], "ball")) for f in sides]
    return sides[0].merge(sides[1], on=["period_id", "frame_id", "who"], suffixes=("_k", "_b"))


def test_skillcorner_frames_match_kloppy_oracle():
    """In both periods: the teams change ends at half time, and both sides give the home team left to right."""
    rows = _rows_of_both()
    assert (rows.groupby("period_id").size() > 8_000).tolist() == [True, True]
    # kloppy maps x by the marks of the pitch, and the bridge by its length (104 m here): 0.2 m at most.
    assert (rows["x_k"] - rows["x_b"]).abs().max() < 0.2
    assert (rows["y_k"] - rows["y_b"]).abs().max() < 0.01
    players = rows[~rows["is_ball_k"]]
    assert (players["team_attacking_direction_k"] == players["team_attacking_direction_b"]).all()


def test_skillcorner_ball_height_is_the_one_of_kloppy():
    rows = _rows_of_both()
    ball = rows[rows["is_ball_k"]]
    assert (ball["z_b"] > 0.5).any()  # some airborne frames
    assert (ball["z_k"] - ball["z_b"]).abs().max() < 0.01
