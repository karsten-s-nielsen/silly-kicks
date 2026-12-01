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

import warnings

import numpy as np
import pandas as pd

# Which providers' feeds carry a per-player detection flag (spec 4.3).
# A null `visibility` is AMBIGUOUS: for a fully-observed provider it means "no flag exists and
# none is needed"; for a detection-aware provider it means "the pipeline DISCARDED the flag"
# (the kloppy gateway hard-codes visibility=None). Reading the second as the first would train
# ghost-GK on interpolator output -- ~80% of SkillCorner keeper positions are extrapolated.
# Gradient Sports joined in refit 4.144.0: every raw GS player and ball object carries VISIBLE / ESTIMATED
# (census of 64 matches: keepers VISIBLE 0.100, outfield 0.401, ball 0.416 of records).
_DETECTION_AWARE_PROVIDERS = frozenset({"skillcorner", "gradientsports"})
# metrica is full optical tracking (all players every frame, NO detection flag) -- fully observed
# like the native providers. Classifying it here keeps ghost-GK trainable on metrica (a pre-PR
# capability the always-run detected-only filter would otherwise crash); metrica's exclusion from
# the registered GKDV corpora is a separate corpus-composition decision (Tier-2 data quality).
_FULLY_OBSERVED_PROVIDERS = frozenset({"sportec", "idsse", "metrica"})

#: The per-provider remedy when a detection-aware provider's ``visibility`` arrives entirely null: how to build frames
#: that keep the flag.
_DETECTION_REMEDY: dict[str, str] = {
    "skillcorner": (
        "the kloppy gateway hard-codes visibility=None. Build these frames with tracking.skillcorner instead, "
        "from input that carries is_visible (the players) and ball_is_detected (the ball)"
    ),
    "gradientsports": (
        "the raw per-object VISIBLE / ESTIMATED flag was not carried. Build these frames with "
        "tracking.gradientsports from input that carries visibility_native and confidence_native "
        "(scripts/_loader_pining reads them from homePlayers / awayPlayers / balls)"
    ),
}

# TF-58 D20: which providers' native feeds carry a RELIABLE dead-ball signal (`ball_state`). skillcorner and
# metrica hard-code ball_state="alive" (tracking/skillcorner.py, tracking/metrica.py), so a stoppage split
# reading only `ball_state` would silently do nothing on them -- they are unobserved BY CONSTRUCTION. Gradient
# Sports is unobserved too: its loader writes a constant "alive" (scripts/_loader_pining.py; owner rulings
# 2026-10-26 and 2026-11-11, ADR-130); its stoppages come from its events (tracking/_stoppages.py).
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
    >>> validate_provider("gradientsports")
    """
    known = _DETECTION_AWARE_PROVIDERS | _FULLY_OBSERVED_PROVIDERS
    if provider not in known:
        raise ValueError(
            f"unclassified provider {provider!r}: add it to _DETECTION_AWARE_PROVIDERS or "
            f"_FULLY_OBSERVED_PROVIDERS -- an unknown provider is NOT assumed observed. "
            f"Known: {sorted(known)}"
        )


class PredatesDetectionMaskWarning(UserWarning):
    """A model bundle carries no record of its ``detection_off`` set (refit 4.144.0): it was fit before the
    detection mask, so it is read with ``main``'s set for its model (``MAIN_DETECTION_OFF``) and scores as on
    ``main``. Its own category: no subclass of another warning (AGENTS.md, warning categories).

    Examples
    --------
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     sorted(recorded_detection_off({}, model="ghost_gk", source="an old bundle"))
    ['gradientsports']
    >>> caught[0].category is PredatesDetectionMaskWarning
    True
    """


def recorded_detection_off(metadata: dict, *, model: str, source: str) -> frozenset[str]:
    """A bundle's ``detection_off`` record (refit 4.144.0), as the model's set at load.

    A bundle that carries one is read with it (validated: only providers the model can switch). A bundle with none --
    every bundle of an earlier release, an older Hub revision, a bundle with no contract -- takes ``main``'s set for
    its model (:data:`MAIN_DETECTION_OFF`) with a :class:`PredatesDetectionMaskWarning` naming that set, so it scores
    as on ``main``. Nothing refuses for this reason.

    Examples
    --------
    >>> sorted(recorded_detection_off({"detection_off": []}, model="xshot_occurrence", source="a refit bundle"))
    []
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     sorted(recorded_detection_off({}, model="xshot_occurrence", source="a bundle of 4.143"))
    ['gradientsports', 'skillcorner']
    """
    if "detection_off" in metadata:
        return validate_detection_off(metadata["detection_off"], model=model)
    main = MAIN_DETECTION_OFF[model]
    warnings.warn(
        f"{source}: the {model} bundle carries no detection_off record (fit before the detection mask); it is "
        f"read with main's set {sorted(main)} and scores as on main (refit 4.144.0)",
        PredatesDetectionMaskWarning,
        stacklevel=3,
    )
    return main


def masking_provider(frames: pd.DataFrame, *, detection_off: frozenset[str]) -> str | None:
    """The provider whose undetected positions the xShot / xCross builders mask (refit 4.144.0).

    A detection-aware provider of ``frames`` that ``detection_off`` does not read as fully observed, else ``None``
    (a fully-observed provider, ``snapshot`` freeze frames, frames with no ``source_provider``, or a switched-off
    provider: no flag is read and nothing raises, as on ``main``). For a masked provider the all-null rule runs over
    the input table once per object kind -- the player rows, then the ball rows; a kind with no row is no all-null
    case -- and raises with the provider's remedy (ADR-069/109). A null flag on single rows reads as undetected.

    Examples
    --------
    >>> import pandas as pd
    >>> gs = pd.DataFrame({"source_provider": ["gradientsports"] * 2, "is_ball": [False, True],
    ...                    "visibility": [True, False]})
    >>> masking_provider(gs, detection_off=frozenset())
    'gradientsports'
    >>> masking_provider(gs, detection_off=frozenset({"gradientsports"})) is None
    True
    """
    if "source_provider" not in frames.columns:
        return None
    provs = {str(p).lower() for p in pd.unique(frames["source_provider"].dropna())}
    hit = sorted(provs & (_DETECTION_AWARE_PROVIDERS - frozenset(detection_off)))
    if not hit:
        return None
    provider = hit[0]
    if "visibility" not in frames.columns:
        raise ValueError(_detection_discarded_message(provider))
    ball = frames["is_ball"].to_numpy(dtype=bool)
    for kind in (~ball, ball):
        flags = frames.loc[kind, "visibility"]
        if len(flags):
            assert_detection_aware_visibility(flags, provider=provider)
    return provider


def drop_undetected(frame: pd.DataFrame, provider: str | None) -> tuple[pd.DataFrame, int | None]:
    """``frame`` without its undetected rows (players and ball) and their count; ``(frame, None)`` when
    ``provider`` is ``None`` (the recipe reads the provider as fully observed). A masked object is read exactly as
    an absent one: a one-position feature is NaN, an aggregate runs over the detected objects only.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"player_id": [7, 9, None], "visibility": [True, False, None]})
    >>> kept, n_masked = drop_undetected(frame, "skillcorner")
    >>> kept["player_id"].tolist(), n_masked
    ([7.0], 2)
    >>> drop_undetected(frame, None)[1] is None
    True
    """
    if provider is None:
        return frame, None
    seen = _truthy_flags(frame["visibility"])
    return frame[seen], int(len(seen) - np.count_nonzero(seen))


def _truthy_flags(flags: pd.Series) -> np.ndarray:
    """``flags`` as a bool array: a missing row is ``False``, every other row its value's truth. Read from the object
    values, so no pandas fill-and-downcast runs (deprecated for an object array since pandas 2.2)."""
    values = flags.to_numpy(dtype=object)
    out = np.zeros(len(values), dtype=bool)
    present = ~pd.isna(values)
    out[present] = values[present].astype(bool)
    return out


def _detection_discarded_message(provider: str) -> str:
    """The remedy message shared by every layer that catches a discarded detection flag.

    Single-sourced so the ghost mask, the materializer guard, and the trainer pre-flight name the
    SAME fix (rebuild via ``tracking.skillcorner``) -- deliberately provider-generic (no
    ``keeper_detection_mask:`` prefix), because it is now surfaced from three call sites where that
    prefix would misdescribe where the failure was caught.
    """
    remedy = _DETECTION_REMEDY.get(provider, "rebuild the frames with the provider's own detection flag")
    return (
        f"provider {provider!r} carries a detection flag, but `visibility` is entirely null -- "
        f"the pipeline discarded it: {remedy}; training on undetected keepers means training "
        "on the interpolator (spec 4.3)."
    )


def assert_detection_aware_visibility(visibility: pd.Series, *, provider: str) -> None:
    """Raise iff ``provider`` is detection-aware and its ``visibility`` is entirely null.

    An empty series raises too (``pd.Series([]).isna().all()`` is ``True``), matching the original
    :func:`keeper_detection_mask` semantics exactly -- no ``len()`` guard. This is the shared rule;
    the returned MASK and the empty->raise trigger are preserved from the original, only the message
    is unified (see :func:`_detection_discarded_message`). Provider classification is the caller's
    responsibility (``keeper_detection_mask`` and the trainer pre-flight both run
    :func:`validate_provider` on their own), so an unknown provider is a no-op here, not a raise.
    """
    if provider in _DETECTION_AWARE_PROVIDERS and visibility.isna().all():
        raise ValueError(_detection_discarded_message(provider))


def detected_mask(visibility: pd.Series, *, provider: str, assume_observed: bool = False) -> np.ndarray:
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
    - ``provider`` in :data:`_DETECTION_AWARE_PROVIDERS` -> the entirely-null trap raises
      (:func:`assert_detection_aware_visibility`), then each row's flag (detected ``True``; extrapolated /
      per-row-null ``False``).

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
    assert_detection_aware_visibility(visibility, provider=provider)
    return _truthy_flags(visibility)


# --- TF-64 GK detection-gate: public keeper-row wrappers over detected_mask (ADR-109) -----------
# The keeper-metric wiring ADR-109 explicitly deferred ("the ~14 GK outputs ... a separate, later
# change"). These two wrappers are that seam: a keeper-position consumer passes the frame it already
# holds, and the wrapper returns the defending keeper's detected position (or NaN) / a per-keeper
# detection verdict, so an undetected SkillCorner keeper goes honest-NaN/drop instead of being read
# as an ~80%-extrapolated position (anti-pattern E7).


#: ``main``'s ``detection_off`` set per model (refit 4.144.0, spec 5.10): the providers whose detection rules
#: this cycle adds for that model. The control fit of a retrain sets exactly this set (the fit of before these rules), a
#: bundle with no record of its set is read with it, and the switch can turn off no other provider.
MAIN_DETECTION_OFF: dict[str, frozenset[str]] = {
    "xshot_occurrence": frozenset({"gradientsports", "skillcorner"}),
    "xcross_attempt": frozenset({"gradientsports", "skillcorner"}),
    "ghost_gk": frozenset({"gradientsports"}),
    "ghost_outfield": frozenset({"gradientsports"}),
    "receiver": frozenset({"gradientsports"}),
}

#: The providers the SHARED seams below let ``detection_off`` read as fully observed: Gradient Sports only. The
#: SkillCorner keeper rules are ``main``'s and stay on whatever the switch says; SkillCorner's detection mask is read by
#: the xShot and xCross builders themselves (spec 5.10).
_SEAM_SWITCHABLE = frozenset({"gradientsports"})


def validate_detection_off(detection_off, *, model: str) -> frozenset[str]:
    """``detection_off`` as a frozenset, refused when it names a provider ``model`` cannot switch.

    >>> sorted(validate_detection_off(["skillcorner", "gradientsports"], model="xshot_occurrence"))
    ['gradientsports', 'skillcorner']
    """
    if model not in MAIN_DETECTION_OFF:
        raise ValueError(f"detection_off: unknown model {model!r}; the switch exists for {sorted(MAIN_DETECTION_OFF)}")
    out = frozenset(str(p) for p in detection_off)
    extra = sorted(out - MAIN_DETECTION_OFF[model])
    if extra:
        raise ValueError(
            f"detection_off {extra} cannot be switched for {model!r}: its switchable providers are "
            f"{sorted(MAIN_DETECTION_OFF[model])}"
        )
    return out


def detection_aware_provider(frames: pd.DataFrame, *, detection_off: frozenset[str] = frozenset()) -> str | None:
    """The detection-aware provider of a frame slice, or ``None`` when the slice is not gated.

    The keeper detection-gate ACTIVATES only for a provider in :data:`_DETECTION_AWARE_PROVIDERS`
    (``skillcorner`` and, since refit 4.144.0, ``gradientsports``). Every other frame set -- fully
    observed, SB360 ``snapshot``, or a ``source_provider`` this taxonomy does not classify (synthetic test
    fixtures, a not-yet-wired feed) -- is read AS-OBSERVED, byte-identical to the pre-gate behaviour
    (test 5 "fully-observed unaffected"). Returns the detection-aware provider name present in the
    slice (so a caller can hand it to :func:`detected_mask`), else ``None``.

    Deliberately NON-raising on an unclassified ``source_provider`` (unlike :func:`validate_provider`):
    a keeper-metric consumer must not crash on an arbitrary provider, and the gate only engages for
    the one detection-aware feed. A detection-aware provider ALWAYS stamps ``source_provider`` (the
    native builder / materializer contract), so a real SkillCorner slice is never silently un-gated;
    the discarded-flag build error stays fail-loud at the materializer guard and inside
    :func:`detected_mask` (the entirely-null trap), which the gate reaches only for ``skillcorner``.
    """
    if "source_provider" not in frames.columns:
        return None
    provs = {str(p).lower() for p in pd.unique(frames["source_provider"].dropna())}
    # refit 4.144.0: a provider in ``detection_off`` that the shared seams may switch is read as fully observed.
    hit = sorted(provs & (_DETECTION_AWARE_PROVIDERS - (frozenset(detection_off) & _SEAM_SWITCHABLE)))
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
      :func:`detected_mask` over that row's ``visibility`` (a present-but-entirely-null flag raises,
      surfacing a discarded detection flag; ADR-109).
    """
    if provider is None or assume_keeper_observed:
        return True if len(keeper_rows) == 1 else None
    if len(keeper_rows) != 1:
        return None
    return bool(detected_mask(keeper_rows["visibility"], provider=provider)[0])


def keeper_detected(
    frame_rows: pd.DataFrame,
    gk_id: object,
    *,
    assume_keeper_observed: bool = False,
    detection_off: frozenset[str] = frozenset(),
) -> bool | None:
    """Was keeper ``gk_id`` actually DETECTED in ``frame_rows``? (spec §3.1, ADR-109).

    ``frame_rows`` is the frame (all players, carrying ``source_provider``); the keeper row is
    selected by ``gk_id`` (dtype-safe via :func:`silly_kicks.id_compat.ids_match`, never raw ``==``)
    and ``~is_ball``, the provider derived via :func:`detection_aware_provider`. Returns ``True`` /
    ``False`` / ``None``. **Callers must map BOTH ``False`` and ``None`` to honest-NaN/drop** --
    treating ``None`` ("not observed") as observed is the fail-OPEN E7 hole this forbids.
    """
    from silly_kicks.id_compat import ids_match

    provider = detection_aware_provider(frame_rows, detection_off=detection_off)
    kr = frame_rows[~frame_rows["is_ball"].astype(bool) & ids_match(frame_rows["player_id"], gk_id).to_numpy()]
    return _keeper_rows_verdict(kr, provider=provider, assume_keeper_observed=assume_keeper_observed)


def resolve_detected_keeper_xy(
    frame_rows: pd.DataFrame, *, assume_keeper_observed: bool = False, detection_off: frozenset[str] = frozenset()
) -> tuple[float, float]:
    """The DETECTED defending-keeper position in ``frame_rows``, or ``(nan, nan)`` (spec §3.1).

    ``frame_rows`` is the keeper candidate set for one team (caller pre-filters ``is_goalkeeper``, as
    the existing ``_gk_x``/``defending_gk_rows`` sites already do; ``~is_ball`` is enforced here). The
    provider is derived from the slice via :func:`detection_aware_provider`. Returns the single
    detected keeper's ``(x, y)``; returns ``(nan, nan)`` when the keeper is absent, ambiguous (not
    exactly one), or present-but-undetected on a detection-aware provider -- so the dependent metric
    honest-NaNs rather than consuming an extrapolated position.
    """
    provider = detection_aware_provider(frame_rows, detection_off=detection_off)
    kr = frame_rows[frame_rows["is_goalkeeper"].astype(bool) & ~frame_rows["is_ball"].astype(bool)]
    if _keeper_rows_verdict(kr, provider=provider, assume_keeper_observed=assume_keeper_observed) is not True:
        return (float("nan"), float("nan"))
    row = kr.iloc[0]
    return (float(row["x"]), float(row["y"]))
