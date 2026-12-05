"""``visibility`` is a flag column (detected or not): every read goes through the flag seam (``silly_kicks._flags``).

The three reads: ``detected_mask`` (the shared detection primitive) and the two keeper-visibility reads in
``tracking/_gk_geometry.py``, through ``_truthy_bool``. Text reads by its word; text that is no true word and no false
word is refused by name, as for ``is_ball`` and ``is_goalkeeper`` (owner ruling 2026-12-04).
"""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.tracking import detected_mask
from silly_kicks.tracking._gk_geometry import _truthy_bool


def test_detected_mask_reads_text_visibility_by_its_word() -> None:
    vis = pd.Series([True, "True", "False", None, False], dtype=object)
    assert detected_mask(vis, provider="skillcorner").tolist() == [True, True, False, False, False]


def test_detected_mask_refuses_text_that_is_no_flag_by_name() -> None:
    with pytest.raises(ValueError, match="flag text 'detected'"):
        detected_mask(pd.Series([True, "detected"], dtype=object), provider="skillcorner")


def test_the_two_keeper_visibility_reads_agree_with_detected_mask() -> None:
    vis = pd.Series([True, "True", "False", None, False], dtype=object)
    assert _truthy_bool(vis).tolist() == detected_mask(vis, provider="skillcorner").tolist()
    with pytest.raises(ValueError, match="flag text 'detected'"):
        _truthy_bool(pd.Series([True, "detected"], dtype=object))
