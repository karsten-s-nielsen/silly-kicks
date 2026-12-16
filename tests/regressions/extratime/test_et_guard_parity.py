"""Cross-provider ET-direction guard parity (spec 2026-05-30 §6, ADR-010).

The three per-period-absolute event converters (Sportec, GS, Metrica) must, on ET-without-flag:
  (a) raise the SAME exception type + standardized message shape (via the shared
      ``require_et_direction`` guard); and
  (b) actually orient ET when the flag IS provided --- the same ET row under
      ``flag=True`` vs ``flag=False`` reflects across the pitch
      (``x_left + x_right == 105``). This catches cross-provider drift where the
      guard fires identically but the post-guard flip math diverges.

Uses the shared RT/ET builders + ``run_converter`` dispatcher in ``_builders.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from regressions.extratime._builders import CASES, run_converter

# case -> the converter's `source` label embedded in the standardized message.
_SOURCE = {
    "sportec_events": "sportec convert_to_actions",
    "gs_events": "gradientsports convert_to_actions",
    "metrica_events": "metrica convert_to_actions",
}


@pytest.mark.parametrize("case", CASES)
def test_all_converters_raise_same_message_shape_on_et_without_flag(case):
    with pytest.raises(ValueError) as exc:
        run_converter(case, et=True, flag=None)
    msg = str(exc.value)
    src = _SOURCE[case]
    assert msg.startswith(f"{src}: data contains ET periods"), msg
    assert "home_team_start_left_extratime" in msg


@pytest.mark.parametrize("case", CASES)
def test_events_et_orientation_reflects_with_flag(case):
    out_left = run_converter(case, et=True, flag=True)
    out_right = run_converter(case, et=True, flag=False)

    # Align the ET subset by row position (same input + same order; only the flag
    # differs), then assert the matching rows reflect across the pitch.
    et_l = out_left[out_left["period_id"].isin([3, 4])].reset_index(drop=True)
    et_r = out_right[out_right["period_id"].isin([3, 4])].reset_index(drop=True)
    assert len(et_l) > 0 and len(et_l) == len(et_r)

    xl = et_l["start_x"].to_numpy(dtype="float64")
    xr = et_r["start_x"].to_numpy(dtype="float64")
    finite = np.isfinite(xl) & np.isfinite(xr)
    assert finite.any(), f"{case}: no finite ET coordinates to compare"
    assert np.allclose(xl[finite] + xr[finite], 105.0, atol=1e-6), (
        f"{case}: ET not reflected by flag: {xl[finite]} vs {xr[finite]}"
    )
