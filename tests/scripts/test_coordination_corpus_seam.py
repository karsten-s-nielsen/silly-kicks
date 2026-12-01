"""The coordination corpus seam the four TF-58 pipelines share (refit 4.144.0: group E retired the worker-partition
machinery that the ADR-128 stage runner replaced): the pipeline population, derived and declared, and the exclusions
gate of the numerics no-flip pass."""

from __future__ import annotations

import json

import pytest

from scripts._coordination_corpus import COORD_EXCLUSION_REASONS, assert_exclusions_declared, read_declared_exclusions
from tests.scripts._script_population import coordination_corpus_drivers

#: The TF-58 corpus pipelines, DECLARED (ADR-056): the derived set must equal it, so a new or renamed coordination
#: pipeline fails loudly here.
_COORDINATION_DRIVERS = (
    "calibrate_coordination",
    "derive_coordination_params",
    "validate_coordination_numerics",
    "validate_team_coordination",
)


def test_coordination_driver_population_is_derivable_and_exact():
    # ADR-056: the gates DERIVE their population (tests.scripts._script_population.coordination_corpus_drivers), they
    # do not trust a hand-kept list. An added pipeline (derived, not declared) or a renamed one both fail here.
    assert coordination_corpus_drivers() == _COORDINATION_DRIVERS


# --------------------------------------------------------------------------- exclusions nit: declared-allow-list gate
def test_read_declared_exclusions_and_the_gate():
    # the declared set is an INPUT with a CLOSED reason vocabulary; the gate refuses an UNDECLARED exclusion and returns
    # the {key: reason} map of what is covered.
    assert read_declared_exclusions(None) == {}
    assert "no_tracking" in COORD_EXCLUSION_REASONS
    declared = {"skillcorner__m2": "no_tracking"}
    assert assert_exclusions_declared(["skillcorner__m2"], declared) == declared  # declared -> covered
    assert assert_exclusions_declared([], declared) == {}  # nothing excluded -> empty map
    with pytest.raises(SystemExit, match="not DECLARED"):
        assert_exclusions_declared(["skillcorner__m9"], declared)  # undeclared -> refuse the subset PASS


def test_read_declared_exclusions_refuses_a_reason_outside_the_vocabulary(tmp_path):
    bad = tmp_path / "decl.json"
    bad.write_text(json.dumps({"skillcorner__m2": "because_i_said_so"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="reason outside"):
        read_declared_exclusions(str(bad))


def test_geometry_rate_gate_is_a_declarable_reason(tmp_path):
    # ADR-115: the SkillCorner spec-4.4 geometry admission gate (ball/player off-pitch RATE) excludes matches at load
    # uniformly across every TF-58 driver; nf_reduce must be able to DECLARE those exclusions with a vocabulary reason.
    assert "geometry_rate_gate" in COORD_EXCLUSION_REASONS
    decl = tmp_path / "decl.json"
    decl.write_text(json.dumps({"skillcorner__m2": "geometry_rate_gate"}), encoding="utf-8")
    declared = read_declared_exclusions(str(decl))  # accepted by the closed vocabulary (RED before the token is added)
    assert declared == {"skillcorner__m2": "geometry_rate_gate"}
    # and the conservation gate is satisfied once the geometry-gate exclusion is declared with that reason.
    assert assert_exclusions_declared(["skillcorner__m2"], declared) == declared
