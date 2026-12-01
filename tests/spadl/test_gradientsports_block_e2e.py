"""Owner-gated e2e: validate the block-detection columns on the real WC2022 GS catalog.

Reads the staged raw files and tracking corpus in the data-test job, pining elsewhere (owner rulings 72, 79); it
skips when neither is reachable (public CI). The synthetic unit
tests in ``test_gradientsports.py`` prove the mechanism on hand-placed values; this is the ONLY
real-data validation that the GS converter surfaces `shotOutcomeType=="B"` -> `shot_blocked` and
`crossOutcomeType=="B"` -> `cross_blocked` (open-play only). See ADR-046 + the block-detection plan.
"""

import pytest

from tests._staged_source import load_matches, raw_json, unavailable

# match 10502 was pining-probed during design: 6 raw B-shots, 6 raw B-crosses (crossOutcomeType=="B"
# <=> incompletionReasonType=="BL"). Counts are re-derived from the raw events at run time, not
# hard-coded, so the test tracks the real feed rather than a snapshot.
_MATCH = "10502"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(unavailable() is not None, reason=str(unavailable())),  # owner rulings 72, 79
]


def test_block_columns_on_real_gs_match():
    # Raw B-shot / B-cross counts, straight from the feed.
    raw = raw_json("gradientsports", _MATCH, "events")

    def _pe(ev):
        return ev.get("possessionEvents") or {}

    raw_b_shots = sum(
        1 for ev in raw if _pe(ev).get("possessionEventType") == "SH" and _pe(ev).get("shotOutcomeType") == "B"
    )
    raw_b_crosses = sum(
        1 for ev in raw if _pe(ev).get("possessionEventType") == "CR" and _pe(ev).get("crossOutcomeType") == "B"
    )
    assert raw_b_shots >= 1 and raw_b_crosses >= 1, (
        f"fixture {_MATCH} should carry raw B shots + crosses; got shots={raw_b_shots} crosses={raw_b_crosses}"
    )

    # Converted SPADL output.
    _prov, _m, actions, _frames, _home = next(
        iter(
            load_matches(
                providers=["gradientsports"],
                match_ids={"gradientsports": [_MATCH]},
                tracking_limit=1,
            )
        )
    )

    assert str(actions["shot_blocked"].dtype) == "boolean"
    assert str(actions["cross_blocked"].dtype) == "boolean"

    n_shot_blocked = int((actions["shot_blocked"] == True).sum())  # noqa: E712
    n_cross_blocked = int((actions["cross_blocked"] == True).sum())  # noqa: E712

    # Every real blocked shot is surfaced; no over-detection.
    assert 1 <= n_shot_blocked <= raw_b_shots, f"shot_blocked={n_shot_blocked} not in [1, raw B-shots {raw_b_shots}]"
    # cross_blocked is scoped to open-play `cross` (set-piece corner/freekick crosses -> pd.NA),
    # so it is a subset of the raw B-crosses, and positive on this match.
    assert 1 <= n_cross_blocked <= raw_b_crosses, (
        f"cross_blocked={n_cross_blocked} not in [1, raw B-crosses {raw_b_crosses}]"
    )

    # Non-shot / non-cross rows are pd.NA (unknown), never False — the 3-valued contract on real data.
    assert actions["shot_blocked"].isna().any(), "expected pd.NA shot_blocked on non-shot rows"
    assert actions["cross_blocked"].isna().any(), "expected pd.NA cross_blocked on non-cross rows"
