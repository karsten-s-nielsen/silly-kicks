"""Public warning categories for tracking features (ADR-041).

These are the package's FIRST public ``Warning`` subclasses (before this, the only
warning-ish classes were two module-private ``IntegrityError`` exceptions), so this module
sets the convention: one module, every category re-exported via ``tracking.__all__``, so a
consumer's ``filterwarnings`` line has a single stable import path across releases.

Categories are deliberately SEPARATE rather than one umbrella: silencing the routine
synthetic-surface notice must not also silence a genuine misuse signal.
"""

from __future__ import annotations

__all__ = [
    "DasCostWarning",
    "GoalkeeperClampWarning",
    "IgnoredSurfaceInputsWarning",
    "MissingFeatureContractWarning",
    "OrientationDisagreementWarning",
    "OrientationUnresolvedWarning",
    "PredatesDeclaredConstantWarning",
    "RunValueCoverageWarning",
    "SyntheticEPVWarning",
    "UnverifiableFeatureContractWarning",
    "ZProvenanceWarning",
]


class ZProvenanceWarning(UserWarning):
    """A provider's ball-z SIGNATURE contradicts its declared ``z_source`` (ADR-125).

    The provider adapter declares ``z_source == "measured"`` but the ball z looks ESTIMATED --
    persistently off-ground (the broadcast-extrapolation tell, e.g. SkillCorner) or all-flat/all-NaN.
    Reported by :func:`silly_kicks.tracking.validate_z_provenance` so a mis-declared adapter cannot
    silently ship an unreliable ``is_aerial``. Ground-level negatives do NOT trigger it (those are
    legitimately-measured ground noise, e.g. Gradient Sports).

    Examples
    --------
    Escalate a mis-declared-provenance corpus to an error in a batch job::

        import warnings
        from silly_kicks.tracking import ZProvenanceWarning

        warnings.filterwarnings("error", category=ZProvenanceWarning)
    """


class GoalkeeperClampWarning(UserWarning):
    """A provider clamps the goalkeeper's tracked position to a hard maximum distance from goal.

    Some broadcast-tracking providers constrain the keeper to a fixed "goalkeeper zone". Measured:
    Gradient Sports pins every keeper at exactly 27.5 m from its own goal and never beyond, so any
    GK-depth / sweeper / ghost-GK analysis on that provider is invalid past the ceiling. The signature
    is a hard ceiling on the keeper's goal-relative x with an anomalous PILEUP at that ceiling (a
    natural keeper has ~0 mass at its max). Reported by
    :func:`silly_kicks.tracking.validate_gk_position_clamp` and emitted automatically when the native
    Gradient Sports adapter builds frames. It is a data-quality NOTICE about the provider, not a
    misuse signal, and its own category so a consumer can silence it without silencing genuine misuse.

    Examples
    --------
    Escalate a clamped-keeper corpus to an error before a GK-positioning study::

        import warnings
        from silly_kicks.tracking import GoalkeeperClampWarning

        warnings.filterwarnings("error", category=GoalkeeperClampWarning)
    """


class SyntheticEPVWarning(UserWarning):
    """OBSO / space-creation / PAUSA is serving the synthetic placeholder EPV surface.

    The synthetic grids (a ``linspace(0.01, 0.3)`` x-ramp for EPV, a centred Gaussian for
    reachability) are unit-scale demo proxies, not production surfaces. Pass a fitted
    ``ExpectedThreat`` via ``xt=`` (or an explicit ``epv_grid=``) for real values.

    Examples
    --------
    Escalate to an error in a production pipeline::

        import warnings
        from silly_kicks.tracking import SyntheticEPVWarning

        warnings.filterwarnings("error", category=SyntheticEPVWarning)
    """


class IgnoredSurfaceInputsWarning(UserWarning):
    """Supplied ``xt=`` / ``epv_grid=`` / ``transition_grid=`` were ignored.

    Raised (as a warning) when a helper reuses already-present columns and therefore never
    consults the surface inputs it was handed. Distinct from
    :class:`SyntheticEPVWarning` on purpose: a caller who silences the routine synthetic
    notice must still hear about genuine misuse.

    Examples
    --------
    Keep misuse loud while muting the routine notice::

        import warnings
        from silly_kicks.tracking import IgnoredSurfaceInputsWarning, SyntheticEPVWarning

        warnings.filterwarnings("ignore", category=SyntheticEPVWarning)
        warnings.filterwarnings("error", category=IgnoredSurfaceInputsWarning)
    """


class MissingFeatureContractWarning(UserWarning):
    """A trained-model artifact carries NO feature contract, so it cannot be verified at all.

    Additive by design: pre-contract artifacts still load, because an artifact predating the
    contract is undeclared rather than known-bad. This is the category meant to be ESCALATED by a
    consumer that wants fail-closed semantics -- and it is escalated in this repo's own CI, where
    the opt-out list is the inventory of contract-less artifacts.

    Deliberately distinct from :class:`UnverifiableFeatureContractWarning`, which covers a contract
    that exists but could not be fully checked. Escalating this one must not turn a probe change
    into a hard failure.

    Examples
    --------
    Fail closed on any artifact that cannot be verified::

        import warnings
        from silly_kicks.tracking import MissingFeatureContractWarning

        warnings.filterwarnings("error", category=MissingFeatureContractWarning)
    """


class UnverifiableFeatureContractWarning(UserWarning):
    """A contract exists but part of it could not be checked on this load.

    Emitted when the probe itself changed (so the recorded fingerprint is not comparable), when a
    recorded constant is no longer declared by the library, or when a real mismatch was waved
    through by ``legacy_override``.

    SEPARATE from :class:`MissingFeatureContractWarning` on purpose. Adding a declared constant
    requires extending the probe, which changes the probe hash for every previously-saved
    artifact; those loads must keep working. If one umbrella category covered both, a consumer
    escalating the missing-contract case would silently turn every probe extension into a hard
    failure across every artifact not yet re-saved.

    Examples
    --------
    Fail closed on a missing contract while a probe change stays a notice::

        import warnings
        from silly_kicks.tracking import (
            MissingFeatureContractWarning,
            UnverifiableFeatureContractWarning,
        )

        warnings.filterwarnings("error", category=MissingFeatureContractWarning)
        warnings.filterwarnings("default", category=UnverifiableFeatureContractWarning)
    """


class OrientationDisagreementWarning(UserWarning):
    """A period's goalkeepers disagree with the frames' orientation, so its positions are missing (ADR-142).

    Emitted by :func:`~silly_kicks.tracking.direction.orient_frames_to_ltr_by_geometry` with
    ``on_disagreement="blank"`` (the Gradient Sports tracking adapter): one warning per period whose home
    goalkeeper (or, with no home keeper, away goalkeeper) has its median ``x`` on the half that the home team
    attacks. The period keeps every row, but ``x``, ``y``, ``vx``, ``vy`` and ``team_attacking_direction`` are
    missing. The check cannot tell a wrong direction flag from player lists given under the wrong teams, and
    a reflection is wrong for the second, so the adapter detects and does not correct.

    A separate category, never a subclass of another: a consumer who must not lose positions without notice
    can make this one an error without changing how the others are handled.

    Examples
    --------
    Treat a period with missing positions as fatal in a production pipeline::

        import warnings
        from silly_kicks.tracking import OrientationDisagreementWarning

        warnings.filterwarnings("error", category=OrientationDisagreementWarning)
    """


class OrientationUnresolvedWarning(UserWarning):
    """``acting_team_attacks_rtl`` could not resolve a direction for ANY action.

    Since 4.80.0 the returned flip is nullable boolean and such a call yields all-``<NA>``, so
    the unresolved state is visible in the value itself. The warning is still emitted because a
    consumer may answer ``<NA>`` with ``.fillna(False)``, which reproduces the original defect:
    NO ADR-028 re-projection is applied, so every away-team action's geometry silently mixes
    coordinate conventions -- an action-LTR anchor against frame-LTR positions. Measured on one
    canonical away action, labelled frames vs the same frames with the direction column dropped
    -- ``nearest_defender_distance`` 7.6158 -> 19.6977, ``receiver_zone_density`` 1 -> 0.

    Not hypothetical: the pining loader shipped SkillCorner frames with
    ``team_attacking_direction`` null on 100% of rows, so an entire provider's action-coupled
    geometry was computed unoriented with no signal of any kind.

    WARN rather than raise, deliberately. Consumers legitimately hold absolute/unlabelled frames
    (ADR-029) and a raise has no reachable remedy inside a converter; fail-closed belongs in CI.
    The one silent case is "there were no actions to flip" -- deliberately narrower than "either
    input was empty", because empty frames with live actions is a caller error.

    Examples
    --------
    Treat an unresolved orientation as fatal in a production pipeline::

        import warnings
        from silly_kicks.tracking import OrientationUnresolvedWarning

        warnings.filterwarnings("error", category=OrientationUnresolvedWarning)
    """


class RunValueCoverageWarning(UserWarning):
    """Some detected off-ball runs could not be valued.

    Emitted once per call with the count of runs whose runner was absent from the linked
    event frame (a tracking-visibility gap, common on broadcast providers), or whose linked
    frame has a needed row with no position or no velocity (a NaN pitch control, decision 32).
    Those runs survive with a NaN value rather than a fabricated zero.

    Examples
    --------
    Treat incomplete coverage as fatal in a batch job::

        import warnings
        from silly_kicks.tracking import RunValueCoverageWarning

        warnings.filterwarnings("error", category=RunValueCoverageWarning)
    """


class DasCostWarning(UserWarning):
    """A DAS call is about to score a LARGE frame set (a full unit) without frame sampling.

    DAS runs a per-frame accessible-space simulation; over a whole match/half (tens of thousands of
    frames) that is minutes-to-hours of CPU (all-frame DAS is ~394 h/season, documented-not-gated,
    ADR-014). Emitted once per call with the frame count and a rough cost estimate so a consumer learns
    the cost BEFORE paying it. Opt out with ``warn_cost=False``. Not a hard gate -- DAS values are
    unchanged.

    Examples
    --------
    Treat an unbudgeted full-unit DAS call as fatal in a batch job::

        import warnings
        from silly_kicks.tracking import DasCostWarning

        warnings.filterwarnings("error", category=DasCostWarning)
    """


class PredatesDeclaredConstantWarning(UserWarning):
    """An artifact was fitted before the library declared one of its constants (ADR-138).

    Emitted at ``load()`` when the library declares a constant that the stored feature contract lacks: the artifact
    predates it, so its inputs were computed the old way. It loads, and the message names the constant and its meaning;
    a ``REVISION_CONTRACT_KEYS`` key refuses unless ``legacy_override=True``. A differing stored value raises (ADR-050).

    SEPARATE from :class:`MissingFeatureContractWarning` and
    :class:`UnverifiableFeatureContractWarning`, not a subclass of either: a consumer can make a
    pre-repair artifact fail closed without changing what the other two categories do.

    Examples
    --------
    Refuse an artifact fitted before a declared constant::

        import warnings
        from silly_kicks.tracking import PredatesDeclaredConstantWarning

        warnings.filterwarnings("error", category=PredatesDeclaredConstantWarning)
    """
