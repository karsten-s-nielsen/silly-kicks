"""Provider visibility taxonomy + the detection-aware visibility-usability rule.

Neutral home (the 4.53.0 ``_id_compat`` precedent, ``docs/PRIVATE_CONSUMERS.md``) for provider-DATA
facts that more than one consumer must obey: the ghost model (keeper detection,
:func:`silly_kicks.tracking._ghost_gk.keeper_detection_mask`), the tc3 materializer (a build-time
guard), and the ghost trainer (a consume-time pre-flight). Kept here rather than in ``_ghost_gk.py``
because "which providers carry a per-player detection flag" is a property of the provider's data, not
of the ghost model -- a general tc3 builder importing from a ghost-private module is the layering
smell this move removes. See ADR (detection-aware visibility guardrails) + the design spec.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import missing_rows

# Which providers' feeds carry a per-player detection flag (spec 4.3).
# A null `visibility` is AMBIGUOUS: for a fully-observed provider it means "no flag exists and
# none is needed"; for a detection-aware provider it means "the pipeline DISCARDED the flag"
# (the kloppy gateway hard-codes visibility=None). Reading the second as the first would train
# ghost-GK on interpolator output -- ~80% of SkillCorner keeper positions are extrapolated, and on 64
# Gradient Sports matches 90% of the keeper positions are (ADR-146).
# Public (cycle 3a): a training script reads the library's own list, never a copy of it (ADR-069).
DETECTION_AWARE_PROVIDERS: frozenset[str] = frozenset({"gradientsports", "skillcorner"})
# metrica is full optical tracking (all players every frame, NO detection flag) -- fully observed
# like the native providers. Classifying it here keeps ghost-GK trainable on metrica (a pre-PR
# capability the always-run detected-only filter would otherwise crash); metrica's exclusion from
# the registered GKDV corpora is a separate corpus-composition decision (Tier-2 data quality).
_FULLY_OBSERVED_PROVIDERS = frozenset({"sportec", "idsse", "metrica"})

# TF-58 D20: which providers' native feeds carry a RELIABLE dead-ball signal (`ball_state`). metrica hard-codes
# ball_state="alive" (tracking/metrica.py), so a stoppage split reading only `ball_state` would silently do nothing
# on it. The files of skillcorner and Gradient Sports give no state, so their frames have none (ADR-145): their
# stoppages come from their events (tracking/_stoppages.py, ADR-130).
_DEAD_BALL_OBSERVED_PROVIDERS = frozenset({"sportec", "idsse"})


def dead_ball_observed(provider: str) -> bool:
    """True iff ``provider``'s native feed carries a reliable dead-ball (`ball_state`) signal (TF-58 D20).

    Calls :func:`validate_provider` first, so an unclassified provider RAISES rather than being assumed
    observed (fail-closed). ``"snapshot"`` (freeze frames) is unclassified and therefore raises.

    Examples
    --------
    >>> dead_ball_observed("sportec")
    True
    >>> dead_ball_observed("skillcorner")
    False
    """
    validate_provider(provider)
    return provider in _DEAD_BALL_OBSERVED_PROVIDERS


def validate_provider(provider: str) -> None:
    """Raise unless ``provider`` is classified as detection-aware or fully observed.

    Single source for the membership rule: :func:`silly_kicks.tracking._ghost_gk.keeper_detection_mask`,
    the tc3 materializer build-time guard, and the ghost trainer's startup check all call this. Two
    copies of the set would drift the moment a provider is added -- and the failure mode of that drift
    is silent, because an unclassified provider only surfaces deep inside a training run, after the
    expensive extraction.

    Raises ``ValueError`` naming the two sets and their current members.

    Examples
    --------
    >>> validate_provider("sportec")
    """
    known = DETECTION_AWARE_PROVIDERS | _FULLY_OBSERVED_PROVIDERS
    if provider not in known:
        raise ValueError(
            f"unclassified provider {provider!r}: add it to DETECTION_AWARE_PROVIDERS or "
            f"_FULLY_OBSERVED_PROVIDERS -- an unknown provider is NOT assumed observed. "
            f"Known: {sorted(known)}"
        )


def _detection_discarded_message(provider: str) -> str:
    """The remedy message shared by every layer that catches a discarded detection flag.

    Single-sourced so the ghost mask, the materializer guard, and the trainer pre-flight name the
    SAME fix (rebuild via ``silly_kicks.bridge``) -- deliberately provider-generic (no
    ``keeper_detection_mask:`` prefix), because it is now surfaced from three call sites where that
    prefix would misdescribe where the failure was caught.
    """
    return (
        f"provider {provider!r} carries a detection flag, but `visibility` is entirely null -- "
        "the pipeline discarded it (the kloppy gateway hard-codes visibility=None). Build these "
        f"frames with silly_kicks.ingest.{provider} and silly_kicks.bridge.to_frames instead; training on "
        "undetected keepers means training on the interpolator (ADR-069)."
    )


def assert_detection_aware_visibility(visibility: pd.Series, *, provider: str) -> None:
    """Raise iff ``provider`` is detection-aware and its ``visibility`` is entirely null.

    An empty series raises too (``pd.Series([]).isna().all()`` is ``True``), matching the original
    :func:`keeper_detection_mask` semantics exactly -- no ``len()`` guard. This is the shared rule;
    the returned MASK and the empty->raise trigger are preserved from the original, only the message
    is unified (see :func:`_detection_discarded_message`). Provider classification is the caller's
    responsibility (``keeper_detection_mask`` and the trainer pre-flight both run
    :func:`validate_provider` on their own), so an unknown provider is a no-op here, not a raise.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.tracking import assert_detection_aware_visibility
    >>> assert_detection_aware_visibility(pd.Series([True, None]), provider="skillcorner")  # a real flag: passes
    >>> try:
    ...     assert_detection_aware_visibility(pd.Series([None, None]), provider="skillcorner")
    ... except ValueError:
    ...     print("refused: the pipeline discarded the detection flag")
    refused: the pipeline discarded the detection flag
    """
    if provider in DETECTION_AWARE_PROVIDERS and visibility.isna().all():
        raise ValueError(_detection_discarded_message(provider))


def detected_mask(
    visibility: pd.Series, *, provider: str, x: pd.Series | None = None, assume_observed: bool = False
) -> np.ndarray:
    """Per-row boolean mask: which rows' player was ACTUALLY DETECTED. Fail-closed (ADR-109).

    The general, player-agnostic form of
    :func:`silly_kicks.tracking._ghost_gk.keeper_detection_mask` (which now delegates here) -- the
    caller passes the ``visibility`` of whatever rows it selected (keeper, outfield, ...). The shared
    seam for every detection consumer: ghost-GK training (via the wrapper), and, in their own cycles,
    TF-58's outfield collective variables and the GK detection-gate.

    Order (ADR-109; matches the historical ``keeper_detection_mask``):

    - :func:`validate_provider` runs FIRST -- **always**, even under ``assume_observed``. A typo'd or
      unclassified provider raises here; the opt-out bypasses only the detection verdict, never the
      provider taxonomy.
    - ``assume_observed=True`` -> all-``True`` (the general opt-out; logged/flagged by the caller,
      never the default, never keyed to a specific consumer).
    - ``provider`` in :data:`_FULLY_OBSERVED_PROVIDERS` -> all-``True`` (no detection flag exists).
    - ``provider`` in :data:`DETECTION_AWARE_PROVIDERS` -> the entirely-null trap raises
      (:func:`assert_detection_aware_visibility`), then ``visibility`` read through the flag seam
      (``silly_kicks._flags``: detected ``True``; extrapolated / per-row-null ``False``; text by its word, and text
      that is no true word and no false word refused by name, as for every flag column).

    ``x``: the position of the same rows, optional. A row with no position is a player whom nobody saw, so a missing
    flag there is no discarded flag: the trap then looks only at the rows that have a position (ADR-146).

    PUBLIC (exported via ``silly_kicks.tracking.__all__``): the shared detection primitive for every
    consumer -- the intra-``tracking`` :func:`keeper_detection_mask`, the TF-64 keeper-row wrappers,
    and cross-package vectorized consumers (gkdv's detected-keeper presence set). Exported rather than
    kept private so cross-package callers import a public seam (the GK detection-gate S3 decision)
    instead of a ``docs/PRIVATE_CONSUMERS.md`` allowlist row on a single-underscore module.
    """
    validate_provider(provider)
    if assume_observed:
        return np.ones(len(visibility), dtype=bool)
    if provider in _FULLY_OBSERVED_PROVIDERS:
        return np.ones(len(visibility), dtype=bool)
    placed = visibility if x is None else visibility[~missing_rows(x.to_frame("x"), "x")]
    if x is None or len(placed):
        assert_detection_aware_visibility(placed, provider=provider)
    return _flag(visibility).to_numpy()


def seen_rows(frame_rows: pd.DataFrame) -> np.ndarray:
    """Per row of frames: was the player seen? Each row is judged by the provider of its own row, so a table with
    matches of two providers gives each its own answer. A row of a provider with no flag, or with no provider, counts
    as seen.

    Examples
    --------
    >>> import pandas as pd
    >>> providers = ["skillcorner", "skillcorner", "sportec"]
    >>> seen_rows(pd.DataFrame({"source_provider": providers, "visibility": [True, False, None], "x": 1.0})).tolist()
    [True, False, True]
    """
    seen = np.ones(len(frame_rows), dtype=bool)
    if "source_provider" not in frame_rows.columns:
        return seen
    names = frame_rows["source_provider"]
    for name in names.dropna().unique():
        provider = str(name).lower()
        if provider in DETECTION_AWARE_PROVIDERS:
            own = names.eq(name).to_numpy(dtype=bool, na_value=False)
            of = frame_rows.loc[own]
            seen[own] = detected_mask(of["visibility"], provider=provider, x=of["x"])
    return seen


# --- The keeper of one frame (ADR-109) ----------------------------------------------------------
# A keeper whom no camera saw has a place too, which the provider estimated. Each reader takes it and says so with a
# mark. A keeper with no row, or with a row that has no place, gives no value.


def detection_aware_provider(frames: pd.DataFrame) -> str | None:
    """The detection-aware provider of a frame slice, or ``None`` when the slice is not gated.

    A place counts as an estimate only for a provider in :data:`DETECTION_AWARE_PROVIDERS`
    (``gradientsports`` and ``skillcorner``). Every other frame set -- fully observed, SB360 ``snapshot``, or a
    ``source_provider`` this taxonomy does not classify (synthetic test fixtures, a not-yet-wired
    feed) -- is read AS-OBSERVED, byte-identical to the pre-gate behaviour. Returns the detection-aware
    provider name present in the slice (so a caller can hand it to :func:`detected_mask`), else ``None``.

    Deliberately NON-raising on an unclassified ``source_provider`` (unlike :func:`validate_provider`):
    a keeper-metric consumer must not crash on an arbitrary provider, and the gate only engages for
    a detection-aware feed. A detection-aware provider ALWAYS stamps ``source_provider`` (the
    native builder / materializer contract), so a real slice of one is never silently un-gated;
    the discarded-flag build error stays fail-loud at the materializer guard and inside
    :func:`detected_mask` (the entirely-null trap), which the gate reaches only for such a provider.
    """
    if "source_provider" not in frames.columns:
        return None
    provs = {str(p).lower() for p in pd.unique(frames["source_provider"].dropna())}
    hit = sorted(provs & DETECTION_AWARE_PROVIDERS)
    return hit[0] if hit else None


def _keeper_rows_verdict(
    keeper_rows: pd.DataFrame, *, provider: str | None, assume_keeper_observed: bool
) -> bool | None:
    """Shared verdict for the defending-keeper candidate rows of ONE frame (spec §3.1).

    ``keeper_rows`` is the already-filtered keeper candidate set (the caller selects ``is_goalkeeper &
    ~is_ball``, optionally for one team). ``provider`` is the detection-aware provider name (from
    :func:`detection_aware_provider`) or ``None`` (the slice is not gated). Returns ``True`` (detected
    / observed), ``False`` (detection-aware, keeper present but NOT detected -> extrapolated), or
    ``None`` (keeper row absent or not exactly one -> not-observed; **never** read as observed).

    - ``provider is None`` (not detection-aware) or ``assume_keeper_observed=True`` (the general
      opt-out; logged by the caller, never default) -> ``True`` iff exactly one keeper row, else
      ``None`` (no detection flag to consult).
    - detection-aware: exactly one keeper row required (else ``None``); the verdict is
      :func:`detected_mask` over that row's ``visibility`` (a position with a null flag raises, surfacing
      a discarded detection flag, ADR-109; a keeper with no flag and no position was not seen).
    """
    if provider is None or assume_keeper_observed:
        return True if len(keeper_rows) == 1 else None
    if len(keeper_rows) != 1:
        return None
    return bool(detected_mask(keeper_rows["visibility"], provider=provider, x=keeper_rows["x"])[0])


def keeper_detected(frame_rows: pd.DataFrame, gk_id: object, *, assume_keeper_observed: bool = False) -> bool | None:
    """Was keeper ``gk_id`` actually DETECTED in ``frame_rows``? (spec §3.1, ADR-109).

    ``frame_rows`` is the frame (all players, carrying ``source_provider``); the keeper row is
    selected by ``gk_id`` (dtype-safe via :func:`silly_kicks.id_compat.ids_match`, never raw ``==``)
    and ``~is_ball``, the provider derived via :func:`detection_aware_provider`. Returns ``True`` /
    ``False`` / ``None``. ``False`` gives a value with a mark: the place is the estimate of the provider. ``None``
    (no row of the keeper, or more than one) gives no value.
    """
    from silly_kicks.id_compat import ids_match

    provider = detection_aware_provider(frame_rows)
    kr = frame_rows[~_flag(frame_rows["is_ball"]) & ids_match(frame_rows["player_id"], gk_id).to_numpy()]
    return _keeper_rows_verdict(kr, provider=provider, assume_keeper_observed=assume_keeper_observed)


def resolve_keeper_xy(frame_rows: pd.DataFrame) -> tuple[float, float, bool | None]:
    """The place of the keeper in ``frame_rows`` and its mark: ``(x, y, estimated)``.

    ``frame_rows`` are the rows of one team in one frame (``is_goalkeeper`` and ``~is_ball`` are enforced here).
    ``estimated`` is ``True`` when the provider placed the keeper and no camera saw them, and ``False`` when they
    were seen or the provider has no flag. No keeper, two keepers and a keeper with no place give
    ``(nan, nan, None)``.
    """
    rows = frame_rows[_flag(frame_rows["is_goalkeeper"]) & ~_flag(frame_rows["is_ball"])]
    provider = detection_aware_provider(frame_rows)
    seen = _keeper_rows_verdict(rows, provider=provider, assume_keeper_observed=False)
    if seen is None or rows.iloc[0][["x", "y"]].isna().any():
        return float("nan"), float("nan"), None
    return float(rows.iloc[0]["x"]), float(rows.iloc[0]["y"]), not seen
