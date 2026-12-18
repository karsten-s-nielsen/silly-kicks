"""StatsBomb 360 parse port -- the direction, the keepers and the seen area of the records.

Shape only, never fetch: the caller owns I/O, matching ``providers/sportec/parse.py``. No new
runtime dependency -- ``statsbombpy`` is a script dependency and is not imported here.

See NOTICE for the StatsBomb Public Data License (non-commercial).
"""

from __future__ import annotations

from .appearances import extract_keeper_appearances
from .parse import (
    acting_side_gk_visible,
    defending_gk_visible,
    observed_pitch_fraction,
)

__all__ = [
    "acting_side_gk_visible",
    "defending_gk_visible",
    "extract_keeper_appearances",
    "observed_pitch_fraction",
]
