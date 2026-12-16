"""ET round-trip of the event converters on made input (spec 2026-05-30 §6 review H, plan Task 8).

IDSSE (Sportec) / Metrica synthetic: these have no ground-truth ET orientation, so they prove **e2e shape +
no-crash + ET presence + bounds**, NOT orientation truth (review c) --- the reflection by the flag is asserted by
``test_et_guard_parity.py``. The deterministic synthesizer is the committed ``_builders.py`` (no separate parquet
to drift; the builder IS the frozen artifact).

The real extra-time window of Gradient Sports match 10517 (``gs_et/``) is read by
``tests/ingest/gradientsports/test_gs_tables.py``.
"""

from __future__ import annotations

import pytest
from regressions.extratime._builders import run_converter

_SYNTH_CASES = ("sportec_events", "metrica_events")


@pytest.mark.parametrize("case", _SYNTH_CASES)
def test_synthetic_et_roundtrip_in_bounds_with_flag(case):
    out = run_converter(case, et=True, flag=True)
    et = out[out["period_id"].isin([3, 4])]
    assert len(et) > 0
    assert et["start_x"].dropna().between(0, 105.0).all()
    assert et["start_y"].dropna().between(0, 68.0).all()


@pytest.mark.parametrize("case", _SYNTH_CASES)
def test_synthetic_et_raises_without_flag(case):
    with pytest.raises(ValueError, match="ET periods"):
        run_converter(case, et=True, flag=None)
