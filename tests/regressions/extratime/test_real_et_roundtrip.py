"""ET round-trip fixtures (spec 2026-05-30 §6 review H, plan Task 8).

- **GS real data** (delivered ``gs_et/frames.parquet``, match 10517, period 3,
  ``meta.home_team_start_left_extratime=True``): the keepers disagree with the
  flag, so the adapter gives the period missing positions and a warning
  (ADR-142); and the loud raise without the flag.
- **IDSSE (Sportec) / Metrica synthetic**: these have no ground-truth ET
  orientation, so they prove **e2e shape + no-crash + ET presence + bounds**, NOT
  orientation truth (review c) --- orientation reflection for all 5 converters is
  already asserted by ``test_et_guard_parity.py``. The deterministic synthesizer
  is the committed ``_builders.py`` (no separate parquet to drift; the builder IS
  the frozen artifact).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from regressions.extratime._builders import run_converter

GS = Path(__file__).resolve().parent / "gs_et"

# SPADL frame bounds (silly_kicks tracking + SPADL action coordinates).
_FIELD_LENGTH = 105.0
_FIELD_WIDTH = 68.0


# --- GS real-data ET round-trip (native GK; ADR-142) ---------------------------------------
#
# Fixture: GS WC2022 knockout match 10517, period 3 (first overtime), the RAW tracking-adapter
# input (x_centered + flags) carrying the NATIVE is_goalkeeper from the roster join -- regenerated
# by scripts/regenerate_gs_et_native_gk.py. Under the file's flag the home keeper sits on the
# attacking half. Until 4.155.0 the adapter reflected the period (ADR-035). The event records of
# 10517 show the cause: Gradient Sports gives the period's player lists under the wrong teams, and
# the direction flag is right (ADR-142). The adapter reads no event records and so cannot tell the
# two causes apart: by the owner's decision of 2026-12-13 03:23 EST it detects and does not correct.


def _gs_inputs():
    frames = pd.read_parquet(GS / "frames.parquet")
    meta = pd.read_parquet(GS / "meta.parquet").iloc[0]
    return frames, meta, int(meta["home_team_id"])


def _home_gk_median_x(out, home_team_id):
    hg = out[(out["team_id"] == home_team_id) & (out["is_goalkeeper"]) & (~out["is_ball"])]
    assert len(hg) > 0, "no native home GK rows in converted output"
    return float(hg["x"].median())


def test_gs_real_et_keepers_that_disagree_with_the_flag_give_missing_positions_and_a_warning():
    from silly_kicks.tracking.gradientsports import convert_to_frames

    frames, meta, home_id = _gs_inputs()
    with pytest.warns(UserWarning, match=r"game=10517 period=3: .*the goalkeeper check disagrees"):
        out, _ = convert_to_frames(
            frames,
            home_team_id=home_id,
            home_team_start_left=bool(meta["home_start_left"]),
            home_team_start_left_extratime=bool(meta["home_team_start_left_extratime"]),
            output_convention="absolute_frame",
        )
    assert len(out) == len(frames)
    et = out[out["period_id"] == 3]
    assert len(et) > 0
    assert et["x"].isna().all()
    assert et["y"].isna().all()
    assert et["team_attacking_direction"].isna().all()


def test_gs_real_et_negated_flag_agrees_with_the_keepers_and_keeps_the_positions():
    """The negated flag agrees with the keepers, so the check passes and the positions stay in bounds.
    The check cannot see that the player lists are under the wrong teams: only the ingestion format,
    which reads the event records, repairs that (ADR-142)."""
    from silly_kicks.tracking.gradientsports import convert_to_frames

    frames, meta, home_id = _gs_inputs()
    out, _ = convert_to_frames(
        frames,
        home_team_id=home_id,
        home_team_start_left=bool(meta["home_start_left"]),
        home_team_start_left_extratime=not bool(meta["home_team_start_left_extratime"]),
        output_convention="absolute_frame",
    )
    assert _home_gk_median_x(out, home_id) < 52.5
    et = out[out["period_id"] == 3]
    assert et["x"].between(0, _FIELD_LENGTH).all()
    assert et["y"].between(0, _FIELD_WIDTH).all()


def test_gs_real_et_raises_without_flag():
    from silly_kicks.tracking.gradientsports import convert_to_frames

    frames, meta, home_id = _gs_inputs()
    with pytest.raises(ValueError, match="ET periods"):
        convert_to_frames(
            frames,
            home_team_id=home_id,
            home_team_start_left=bool(meta["home_start_left"]),
            home_team_start_left_extratime=None,
            output_convention="absolute_frame",
        )


# --- IDSSE (Sportec) / Metrica synthetic ET round-trip ---------------------

_SYNTH_CASES = ("sportec_tracking", "sportec_events", "metrica_events")
_COORD = {
    "sportec_tracking": ("x", "y"),
    "sportec_events": ("start_x", "start_y"),
    "metrica_events": ("start_x", "start_y"),
}


@pytest.mark.parametrize("case", _SYNTH_CASES)
def test_synthetic_et_roundtrip_in_bounds_with_flag(case):
    out = run_converter(case, et=True, flag=True)
    et = out[out["period_id"].isin([3, 4])]
    assert len(et) > 0
    xcol, ycol = _COORD[case]
    assert et[xcol].dropna().between(0, _FIELD_LENGTH).all()
    assert et[ycol].dropna().between(0, _FIELD_WIDTH).all()


@pytest.mark.parametrize("case", _SYNTH_CASES)
def test_synthetic_et_raises_without_flag(case):
    with pytest.raises(ValueError, match="ET periods"):
        run_converter(case, et=True, flag=None)
