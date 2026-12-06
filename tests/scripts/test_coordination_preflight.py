"""ADR-069 Layer 2 for the TF-58 raw-artifact corpus (spec 8.3; owner ruling 2026-10-03).

Every TF-58 corpus pass loads, BEFORE any compute, one detection-aware match per provider in its slice through the
pass's own loader and refuses -- with the ADR-069 native-rebuild remedy -- when that match's ``visibility`` flag was
discarded. A loader path that throws the flag away is caught at the start of the pass, never deep in it (the ADR-069
incident failed an hour in). The per-match ``detected_mask`` trap stays for a single match's hole.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _fake_corpus import SpyLoader, make_loaded, make_ref  # noqa: E402

from scripts._coordination_corpus import visibility_preflight  # noqa: E402
from tests.coordination._fixtures import make_coordination_match  # noqa: E402
from tests.scripts._script_population import coordination_corpus_drivers  # noqa: E402

# DERIVED, not hand-listed (ADR-056): the pipelines that run the shared pre-flight stage, the population
# the corpus-seam gate uses, single-sourced in `_script_population`. A new TF-58 corpus driver is covered automatically.
_DRIVERS = coordination_corpus_drivers()


def _skillcorner(match_id: str, *, discarded: bool):
    frames = make_coordination_match(seconds=10.0, hz=10.0, provider="skillcorner")
    if discarded:
        frames["visibility"] = None  # the kloppy gateway's signature (ADR-069)
    return make_loaded("skillcorner", match_id, frames=frames)


def test_a_discarded_detection_flag_is_refused_before_the_pass():
    loader = SpyLoader({("skillcorner", "m1"): _skillcorner("m1", discarded=True)})
    with pytest.raises(ValueError, match=r"tracking\.skillcorner"):
        visibility_preflight([make_ref("skillcorner", "m1")], loader)


def test_one_match_per_detection_aware_provider_and_none_for_fully_observed():
    loader = SpyLoader({("skillcorner", m): _skillcorner(m, discarded=False) for m in ("m1", "m2")})
    refs = [make_ref("sportec", "s1"), make_ref("skillcorner", "m1"), make_ref("skillcorner", "m2")]
    visibility_preflight(refs, loader)
    assert [key for key, _kw in loader.calls] == [("skillcorner", "m1")]


def test_a_match_that_fails_to_load_is_skipped_for_the_next():
    # a download/parse failure is a per-match problem the pass records; the pre-flight checks the next match instead
    loader = SpyLoader(
        {("skillcorner", "m2"): _skillcorner("m2", discarded=True)},
        fail={("skillcorner", "m1")},
    )
    with pytest.raises(ValueError, match=r"tracking\.skillcorner"):
        visibility_preflight([make_ref("skillcorner", "m1"), make_ref("skillcorner", "m2")], loader)
    assert [key for key, _kw in loader.calls] == [("skillcorner", "m1"), ("skillcorner", "m2")]


def test_the_probe_is_bounded_to_attempts_loads_per_provider():
    # The justification of its ADR-052 Rule C exemption (_UNSHARDED_LOOP_EXEMPT): a bounded probe, never a corpus
    # pass. After `attempts` failed loads of a provider it stops; the per-match trap stays that provider's guard.
    refs = [make_ref("skillcorner", f"m{i}") for i in range(1, 6)]
    loader = SpyLoader({}, fail={("skillcorner", f"m{i}") for i in range(1, 6)})
    with pytest.warns(UserWarning, match="could not verify"):  # every probed match failed -> unverified, warned (nit)
        visibility_preflight(refs, loader, attempts=3)
    assert [key for key, _kw in loader.calls] == [("skillcorner", "m1"), ("skillcorner", "m2"), ("skillcorner", "m3")]


def test_a_provider_whose_probed_matches_all_fail_is_WARNED_not_silent():
    # nit: all attempts of a detection-aware provider failing to load leaves its visibility flag unverified at the pass
    # boundary -- a gap that must be recorded (a warning), not only printed per match.
    loader = SpyLoader({}, fail={("skillcorner", "m1"), ("skillcorner", "m2")})
    with pytest.warns(UserWarning, match=r"could not verify \['skillcorner'\]"):
        visibility_preflight([make_ref("skillcorner", "m1"), make_ref("skillcorner", "m2")], loader, attempts=2)


def test_a_fully_verified_provider_does_not_warn():
    # the other side: when the provider IS verified, no unverified-gap warning fires.
    import warnings as _w

    loader = SpyLoader({("skillcorner", "m1"): _skillcorner("m1", discarded=False)})
    with _w.catch_warnings():
        _w.simplefilter("error")  # any warning would fail here
        visibility_preflight([make_ref("skillcorner", "m1")], loader)


@pytest.mark.parametrize("driver", _DRIVERS)
def test_every_corpus_pass_needs_the_preflight(driver):
    # Registry gate (ADR-056 style, the population DERIVED): every corpus pass (an ItemStage) of every coordination
    # pipeline runs after the ADR-069 Layer-2 pre-flight stage, so a discarded flag refuses before any unit computes.
    import importlib

    from scripts._stages import ItemStage

    pipeline = importlib.import_module(f"scripts.{driver}").PIPELINE
    names = [s.name for s in pipeline.stages]
    passes = [s for s in pipeline.stages if isinstance(s, ItemStage)]
    assert passes  # non-vacuity: the pipeline has corpus passes
    for stage in passes:
        assert "preflight" in stage.needs, f"{driver}.{stage.name} walks the corpus without the Layer-2 pre-flight"
        assert names.index("preflight") < names.index(stage.name)


def test_the_preflight_stage_refuses_before_any_compute(monkeypatch):
    # behaviour, end to end: the pipelines' pre-flight stage meets a discarded flag and refuses (every pass needs it)
    from typing import cast

    import scripts._coordination_corpus as cc
    from scripts._stages import RunContext

    loaded = _skillcorner("m1", discarded=True)
    monkeypatch.setattr(cc, "staged_refs", lambda ctx: [make_ref("skillcorner", "m1")])
    monkeypatch.setattr(cc, "staged_load_match", lambda ref, ctx: loaded)
    with pytest.raises(ValueError, match=r"tracking\.skillcorner"):
        cc.preflight_stage().work("only", cast("RunContext", SimpleNamespace()))
