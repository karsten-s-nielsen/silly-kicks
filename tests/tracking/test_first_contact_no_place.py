"""`first_contact_in_window` and a contact with no period or no time (ADR-141).

One such contact is no candidate. A table in which no contact has a period and a time is refused by name: its one
result would read as "no contact in the window".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import BALL_HAS_EACH_POSITION, add_ball_contacts, first_contact_in_window
from tests.invariants._no_time import actions
from tests.tracking._add_star_catalogue import _ball_contact_scene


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


@pytest.mark.parametrize(
    ("after", "states"),
    [
        (0.3, ["no_contact", "no_contact", "contact"]),  # the first contact is at 0.4 s
        (0.7, ["not_known", "not_known", "contact"]),
    ],
)
def test_a_contact_before_the_latest_second_of_the_next_action_is_not_known(after, states):
    """The action in the middle has no time. The window before it ends with it, and its own window starts there."""
    out = add_ball_contacts(actions("1 pass 0", "1 pass ?", f"2 pass {after}"), _ball_contact_scene()[1])
    assert out["first_contact_state"].tolist() == states
    assert out["first_contact_time"].notna().tolist() == [state == "contact" for state in states]
