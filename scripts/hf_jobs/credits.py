"""The StatsBomb data credit of a model fit on StatsBomb open data (owner ruling 22, 2026-11-23).

The StatsBomb Public Data User Agreement (clause 1.4) and the open-data README ask any publication of analysis
formed from the data to state StatsBomb as the source and to show the StatsBomb logo. The credit is ONE generated
card region (``data_credit``). The artifact manifest (`scripts.hf_jobs.manifest`) requires and renders it on the card
of every artifact fit on a StatsBomb dataset; each StatsBomb trainer's card renderer emits it in-job, so a re-fit
keeps it. This module holds only the credit, so a trainer's import closure does not reach the card manifest (the I1
gate, ADR-123 Amendment B; owner ruling 74).
"""

from __future__ import annotations

#: The manifest datasets that are StatsBomb open data (events and 360 freeze frames): a model fit on one credits
#: StatsBomb on its card (owner ruling 22, 2026-11-23; the StatsBomb Public Data User Agreement, clause 1.4).
STATSBOMB_DATASETS = frozenset({"sb_open", "sb360"})
#: The StatsBomb logo the credit shows: StatsBomb's own file in its open-data repository, at the revision our
#: `sb_open` dataset pins -- linked, never copied (no StatsBomb brand asset ships in this repository or the wheel).
STATSBOMB_LOGO_URL = (
    "https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/"
    "img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png"
)
#: The one credit line (the region `data_credit`): the source stated as StatsBomb, the terms named, the logo shown.
STATSBOMB_CREDIT = (
    "**Data source: StatsBomb.** Fit on StatsBomb Open Data (https://github.com/statsbomb/open-data), used under "
    f"the StatsBomb Public Data User Agreement (non-commercial). ![StatsBomb]({STATSBOMB_LOGO_URL})"
)


def credit_region() -> str:
    """The `data_credit` region with its markers, for a card renderer (a re-fit keeps the credit)."""
    return f"<!-- generated:data_credit -->{STATSBOMB_CREDIT}<!-- /generated:data_credit -->"
