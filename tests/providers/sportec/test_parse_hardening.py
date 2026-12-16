"""Silent-degradation guard on the DFL parse+shape port (see ``parse.py`` LOCAL HARDENING).

Sibling to ``test_parse_port_parity.py``, deliberately NOT folded into it: that file's
stated scope is "the port reproduces GENUINE lakehouse output" (golden parity), whereas
these are behavioural unit guards on the silly-kicks-local hardening helper, which by
construction produces NO change against the golden. Keeping them apart keeps the parity gate
readable as a single-purpose contract.

The hardened path was **silently degrading**, not failing: the ET integrity check keyed on
``period_id``, a column the events shape does not have (it has ``period``), so the RuntimeError
branch could never fire.
"""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.providers.sportec import (
    derive_idsse_home_team_start_left,
    derive_idsse_home_team_start_left_extratime,
)

_HOME = "DFL-CLU-000008"
_AWAY = "DFL-CLU-00000G"


def _events(*, period_col: str | None, periods: list[int], et_kickoff: bool) -> pd.DataFrame:
    """Minimal shaped-events frame.

    ``period_col=None`` omits the period column entirely (neither name present).
    """
    rows = [
        {
            "event_type": "KickOff",
            "kickoff_game_section": "firstHalf",
            "kickoff_team_left": _HOME,
            "_period": 1,
        }
    ]
    if et_kickoff:
        rows.append(
            {
                "event_type": "KickOff",
                "kickoff_game_section": "extraTimeFirstHalf",
                "kickoff_team_left": _AWAY,
                "_period": 3,
            }
        )
    # Filler non-KickOff rows carrying the periods this match actually contains.
    for p in periods:
        rows.append(
            {
                "event_type": "Play",
                "kickoff_game_section": None,
                "kickoff_team_left": None,
                "_period": p,
            }
        )
    df = pd.DataFrame(rows)
    if period_col is None:
        return df.drop(columns=["_period"])
    return df.rename(columns={"_period": period_col})


# ---------------------------------------------------------------------------
# Concern 1 -- the ET integrity check that could never fire
# ---------------------------------------------------------------------------
def test_et_guard_fires_on_period_keyed_frame():
    """THE case that was silently skipped: the events shape keys period as ``period``.

    RED by reverting ``_resolve_period_column`` to the lifted
    ``"period_id" in events.columns and ...`` -- ``has_et_periods`` goes False and this
    returns None instead of raising.
    """
    events = _events(period_col="period", periods=[1, 2, 3], et_kickoff=False)
    with pytest.raises(RuntimeError, match="ET periods"):
        derive_idsse_home_team_start_left_extratime(events, _HOME)


def test_et_guard_fires_on_period_id_keyed_frame():
    """No regression: a table that keys period as ``period_id``."""
    events = _events(period_col="period_id", periods=[1, 2, 4], et_kickoff=False)
    with pytest.raises(RuntimeError, match="ET periods"):
        derive_idsse_home_team_start_left_extratime(events, _HOME)


def test_et_guard_raises_when_no_period_column():
    """ "Could not check" must not be indistinguishable from "check passed".

    RED by making ``_resolve_period_column`` return a default / fall through to False.
    """
    events = _events(period_col=None, periods=[], et_kickoff=False)
    with pytest.raises(RuntimeError, match="no period column"):
        derive_idsse_home_team_start_left_extratime(events, _HOME)


@pytest.mark.parametrize("period_col", ["period", "period_id"])
def test_no_et_periods_returns_none(period_col):
    """Non-vacuity for the two guard tests above: a regulation match still returns None.

    Without this, a helper that raised unconditionally would pass them for the wrong reason.
    """
    events = _events(period_col=period_col, periods=[1, 2], et_kickoff=False)
    assert derive_idsse_home_team_start_left_extratime(events, _HOME) is None


@pytest.mark.parametrize("period_col", ["period", "period_id"])
def test_et_value_derived_when_kickoff_present(period_col):
    """Non-vacuity: with ET periods AND ET KickOff metadata, the real value comes back."""
    events = _events(period_col=period_col, periods=[1, 2, 3], et_kickoff=True)
    assert derive_idsse_home_team_start_left_extratime(events, _HOME) is False
    assert derive_idsse_home_team_start_left_extratime(events, _AWAY) is True


def test_first_half_derivation_is_unaffected_by_period_column():
    """The sibling ``derive_idsse_home_team_start_left`` reads no period column at all --
    its guard is unconditional and was never disabled. Pinned so a future "consistency"
    refactor cannot introduce the same latent gate here."""
    for period_col in ("period", "period_id", None):
        events = _events(period_col=period_col, periods=[1, 2], et_kickoff=False)
        assert derive_idsse_home_team_start_left(events, _HOME) is True
        assert derive_idsse_home_team_start_left(events, _AWAY) is False
