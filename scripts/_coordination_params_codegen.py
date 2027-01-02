"""Deterministic code generator for ``silly_kicks/coordination/_provider_params_generated.py`` (A3).

The generated module is the ONE place the coordination Tier-B numbers live: D1's pooled derivation with its
per-provider values (``BASE_SOURCE = "derivation"``), or the interim R4 table with no derivation
(``BASE_SOURCE = "interim"``). ``render_generated_params`` is pure and deterministic (sorted keys, ``repr(float(...))``
floats), so the committed file is exactly the render of the committed ``derivation.json``
(``test_codegen_reproduces_the_committed_derivation_module``). ``INTERIM_BASE`` is the single written copy of the R4
numbers, each with its rule; D1 computes with them.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from silly_kicks.coordination import CoordinationParams

GENERATED_PATH = pathlib.Path("silly_kicks/coordination/_provider_params_generated.py")

# The eight COORD_METHOD_FAMILIES (asserted against the vocabulary in tests/coordination/test_config.py).
_FAMILIES = (
    "relative_phase",
    "cross_correlation",
    "vector_coding",
    "coherence",
    "spectral",
    "cluster",
    "team_sync",
    "rsi",
)
# The twelve TEAM_SIGNALS.
_TEAM_SIGNALS = (
    "centroid_x",
    "centroid_y",
    "team_length",
    "team_width",
    "stretch_index",
    "stretch_x",
    "stretch_y",
    "spread",
    "convex_hull_area",
    "defensive_line_x",
    "compactness_x",
    "back_line_high_x",
)
# min_shift_s covers the team signals plus the per-player signals and the cluster amplitude series.
_SHIFT_SIGNALS = (*_TEAM_SIGNALS, "player_x", "player_y", "cluster_amplitude")

#: The R4 interim table -- the ONLY place these numbers are written (A3). Scalars carry their rule inline.
INTERIM_BASE: Mapping[str, Any] = {
    "butterworth_cutoff_hz": 0.4,  # R4: Winter residual-analysis interim cutoff (Hz)
    "max_detection_gap_s": 0.5,  # R4: interim bridge for a detection gap (s)
    "band_low_cpm": 0.22,  # R4: analysis band low edge (cycles/min)
    "band_high_cpm": 0.83,  # R4: analysis band high edge (cycles/min)
    "welch_segment_s": 400.0,  # R4: Welch segment length (s)
    "possession_gap_s": 2.0,  # R4: same-team NA-gap bridge for frames possessions (s)
    "min_observed_fraction": {fam: 0.5 for fam in _FAMILIES},  # R4: per-family detection-coverage floor
    "min_observed_fraction_by_construct": {},  # a metric with a lower floor of its own: only D1 can find one
    "vc_epsilon": {sig: 0.0 for sig in _TEAM_SIGNALS},  # R4: vector-coding stationarity epsilon (interim 0 = off)
    "min_shift_s": {sig: 60.0 for sig in _SHIFT_SIGNALS},  # R4: surrogate minimum time shift (s)
}

_DOCSTRING = '''"""GENERATED -- coordination Tier-B base + per-provider parameter values (A3 single source).

``BASE_SOURCE`` is ``"derivation"`` for the values of ``docs/research/tf58_team_coordination/derivation.json``, and
``"interim"`` for the R4 table. This module imports NOTHING from the package (no import cycle) -- the key lists are
literal, and ``tests/coordination/test_config.py`` asserts they match the canonical vocabularies.

Do not hand-edit: ``scripts._coordination_params_codegen.render_generated_params`` renders it from that file."""'''


#: The line limit of the repository. The name of a construct can pass it.
_LINE_LENGTH = 120


def _fmt_scalar(value: Any) -> str:
    if isinstance(value, bool):  # guard: bool is an int subclass
        return repr(value)
    if isinstance(value, float):
        return repr(float(value))
    return repr(value)


def _fmt_value(value: Any, indent: int) -> str:
    """Render a value ruff-canonically: scalars inline; Mappings as a multi-line, sorted, trailing-comma dict
    (the magic trailing comma keeps ruff from collapsing it, so the output is byte-stable under ``ruff format``)."""
    if isinstance(value, Mapping):
        if not value:
            return "{}"
        pad, inner = " " * indent, " " * (indent + 4)
        rows = [f'{inner}"{k}": {_fmt_value(value[k], indent + 4)},' for k in sorted(value)]
        rows = [r + "  # noqa: E501" if len(r.split("\n")[0]) > _LINE_LENGTH else r for r in rows]
        return "\n".join(["{", *rows, pad + "}"])
    return _fmt_scalar(value)


def _render_params_dict(name: str, annotation: str, params: Mapping[str, Any]) -> str:
    lines = [f"{name}: {annotation} = {{"]
    for key in sorted(params):
        lines.append(f'    "{key}": {_fmt_value(params[key], 4)},')
    lines.append("}")
    return "\n".join(lines)


def render_generated_params(derivation: Mapping[str, Any] | None) -> str:
    """Render the generated module text from D1's ``derivation`` (``{"pooled": <base params>, "providers": {provider:
    <params>}}``); ``None`` renders the interim R4 table with no per-provider override."""
    base_source, base, providers = generated_maps(derivation)
    parts = [
        _DOCSTRING,
        "",
        "from __future__ import annotations",
        "",
        f'BASE_SOURCE: str = "{base_source}"',
        "",
        _render_params_dict("BASE_COORDINATION_PARAMS", "dict[str, object]", base),
        "",
        _render_params_dict_providers(providers),
        "",
    ]
    return "\n".join(parts)


def generated_maps(derivation: Mapping[str, Any] | None) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """``(base_source, base, providers)`` -- the values the generated module holds for this derivation.

    Single-sourced: :func:`render_generated_params` writes exactly these, and :func:`params_from_derivation` builds
    params from exactly these, so a run that computes from its own derivation sees what the committed module will hold.
    """
    if derivation is None:
        return "interim", dict(INTERIM_BASE), {}
    base = {"min_observed_fraction_by_construct": {}, **derivation["pooled"]}
    return "derivation", base, dict(derivation["providers"])


def params_from_derivation(provider: str, derivation: Mapping[str, Any]) -> CoordinationParams:
    """``provider``'s :class:`CoordinationParams` from ``derivation``. Identical to
    ``CoordinationParams.for_provider(provider)`` once ``render_generated_params(derivation)`` is committed: the same
    maps, the same merge."""
    from silly_kicks.coordination import CoordinationParams

    if derivation is None:
        raise ValueError(f"no derivation for {provider!r}: the interim values are no final parameters")
    _source, base, providers = generated_maps(derivation)
    kwargs = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in base.items()}
    return dataclasses.replace(CoordinationParams(), **kwargs).with_override(providers.get(provider, {}))


def _render_params_dict_providers(providers: Mapping[str, Any]) -> str:
    if not providers:
        return "PROVIDER_COORDINATION_PARAMS: dict[str, dict[str, object]] = {}"
    lines = ["PROVIDER_COORDINATION_PARAMS: dict[str, dict[str, object]] = {"]
    for provider in sorted(providers):
        lines.append(f'    "{provider}": {{')
        for key in sorted(providers[provider]):
            lines.append(f'        "{key}": {_fmt_value(providers[provider][key], 8)},')
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines)
