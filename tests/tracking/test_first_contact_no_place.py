"""`first_contact_in_window` and a contact with no period or no time (ADR-141).

One such contact is no candidate. A table in which no contact has a period and a time is refused by name: its one
result would read as "no contact in the window".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import BALL_HAS_EACH_POSITION, first_contact_in_window


def _contacts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period_id": [1, 1],
            "time_seconds": [1.0, 2.0],
            "player_id": [7, 8],
            "frame_id": [10, 20],
            "contact_source": ["tracking", "tracking"],
        }
    )


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_a_table_with_no_placed_contact_is_refused_by_name(column):
    found = first_contact_in_window(_contacts(), 1, 0.0, 5.0, ball_gaps=BALL_HAS_EACH_POSITION)
    assert found.contact is not None and found.contact["player_id"] == 7  # non-vacuous: a contact is found
    with pytest.raises(ValueError, match="no contact has a period_id and a time_seconds"):
        first_contact_in_window(_contacts().assign(**{column: np.nan}), 1, 0.0, 5.0, ball_gaps=BALL_HAS_EACH_POSITION)


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
def test_a_contact_with_no_place_is_no_candidate(column):
    contacts = _contacts()
    contacts[column] = contacts[column].astype("float64")
    contacts.loc[0, column] = np.nan
    found = first_contact_in_window(contacts, 1, 0.0, 5.0, ball_gaps=BALL_HAS_EACH_POSITION)
    assert found.contact is not None and found.contact["player_id"] == 8
