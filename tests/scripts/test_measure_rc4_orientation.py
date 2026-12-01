"""The RC4 measurement driver's pipeline, exercised without the corpus.

`measure()` needs a real match, so the driver's pipeline -- one unit per provider, the one-row-frame contract, the
unit round trip and the `distinct_labels` JSON encode/decode -- would otherwise ship having never executed. That is
the gap this file closes: the provider measurement is stubbed and the staged corpus is a tiny synthetic one;
everything around them is real (refit 4.144.0: an ADR-128 pipeline, run in process by
`tests/scripts/_stage_harness.run_in_process`).

Why it matters here specifically: this driver exists BECAUSE the original RC4 measurement was an
ad-hoc pass whose numbers could not be re-derived. A committed replacement that has never run would
reproduce the same problem one level up.

On the load seam (ADR-052 D14): `measure` does not load -- the load is the unit's, keyed on (provider, match_id).
A load failure is therefore a RECORDED unit failure that stops the report, never a memoized error unit.
"""

from __future__ import annotations

import json

import pytest

import scripts.measure_rc4_orientation as mod
from tests.scripts._stage_harness import PROV, StageIncompleteError, export, run_in_process

_FAKE = {
    "skillcorner": {
        "match_id": "1886347",
        "n_frames": 43458,
        "player_rows": 956076,
        "unlabelled_fraction": 1.0,
        "distinct_labels": [],
        "n_actions": 1197,
        "n_flip_true": 0,
        "flip_true_fraction": 0.0,
        "orientation_warnings": 1,
    },
    "idsse": {
        "match_id": "DFL-MAT-J03WMX",
        "n_frames": 145967,
        "player_rows": 3211274,
        "unlabelled_fraction": 0.0,
        "distinct_labels": ["ltr", "rtl"],
        "n_actions": 1363,
        "n_flip_true": 718,
        "flip_true_fraction": 0.5267791636096845,
        "orientation_warnings": 0,
    },
}


def _stub_measure(monkeypatch, fn=None):
    """Stub `measure(item)` -> a dict keyed by `item.provider` (the unit's provider)."""
    monkeypatch.setattr(mod, "measure", fn or (lambda item, **_kw: dict(_FAKE[item.provider])))


def _run(tmp_path, *args, label: str = "prefix", prov=None):
    """The pipeline in process over a staged corpus of one SkillCorner and one idsse match (built once per
    ``tmp_path``); the artifact it writes."""
    from scripts._toy_corpora import build_flat_corpus, stage_homes

    data = tmp_path / "data"
    if not data.exists():
        stage_homes(build_flat_corpus(data / "tc", n_games=2, providers=("skillcorner", "idsse"), n_frames=4))
    ctx = run_in_process(mod.PIPELINE, ["--dataset", "tc", "--label", label, *args], store=tmp_path / "store",
                         data_root=data, prov=prov)  # fmt: skip
    return json.loads((export(ctx, tmp_path / "out") / f"{label}_measurement.json").read_text(encoding="utf-8")), ctx


def test_run_round_trips_every_field_through_the_unit_seam(tmp_path, monkeypatch):
    """The real unit + parquet round trip, with only the provider measurement stubbed."""
    _stub_measure(monkeypatch)
    record, _ctx = _run(tmp_path)
    assert set(record) == {"_provenance", "skillcorner", "idsse"}
    for provider, expected in _FAKE.items():
        assert record[provider] == expected, f"{provider} did not survive the unit round trip"


def test_distinct_labels_survives_as_a_LIST_not_a_json_string(tmp_path, monkeypatch):
    """The one field that needs encoding, asserted on both shapes.

    `distinct_labels` is a list, and a parquet row wants scalars, so the unit json-encodes it on the way in and the
    report decodes it on the way out. A silent failure here yields the STRING '["ltr","rtl"]' in the artifact, which
    still looks plausible in a JSON file -- exactly the class of defect that is only caught by asserting the type,
    not the presence.
    """
    _stub_measure(monkeypatch)
    record, _ctx = _run(tmp_path, label="postfix")
    assert record["idsse"]["distinct_labels"] == ["ltr", "rtl"]
    assert isinstance(record["idsse"]["distinct_labels"], list)
    # and the empty case, which is what the pre-fix SkillCorner side actually produces
    assert record["skillcorner"]["distinct_labels"] == []


def test_provenance_block_carries_the_ADR052_vocabulary(tmp_path, monkeypatch):
    """`run_commit` / `run_tree_dirty` / `run_tree_state`, plus the corpus bound.

    The shipped artifacts predate this driver and use the bare key `commit`; the whole point of
    committing a producer was to converge on ADR-052's names, so assert them rather than assume.
    """
    _stub_measure(monkeypatch)
    record, _ctx = _run(tmp_path, "--tracking-limit", "3000", "--allow-capped-overwrite")
    prov = record["_provenance"]
    assert prov["run_commit"] == PROV["commit"]
    assert prov["run_tree_dirty"] is False
    assert prov["run_tree_state"] == "clean"
    # The CAP must be recorded even when set -- an unrecorded one is the defect this driver exists for.
    assert prov["tracking_limit"] == 3000
    assert prov["max_per_provider"] == 1


def test_a_second_run_RESUMES_from_the_units_instead_of_re_measuring(tmp_path, monkeypatch):
    """The property adopting the unit seam was supposed to buy, asserted rather than assumed."""
    calls: list[str] = []
    _stub_measure(monkeypatch, lambda item, **_kw: (calls.append(item.provider), dict(_FAKE[item.provider]))[1])
    first, _ctx = _run(tmp_path)
    assert sorted(calls) == ["idsse", "skillcorner"]
    calls.clear()
    second, _ctx = _run(tmp_path)
    assert calls == [], f"re-measured {calls} instead of resuming from the units"
    assert second == first, "the resumed run did not reproduce the first"


def test_a_FAILING_provider_raises_rather_than_writing_a_partial_artifact(tmp_path, monkeypatch):
    """A half-measured artifact is worse than none: it looks complete and cites two providers."""

    def _boom(item, **_kw):
        if item.provider == "skillcorner":
            raise RuntimeError(f"{item.provider} exploded")
        return dict(_FAKE[item.provider])

    _stub_measure(monkeypatch, _boom)
    with pytest.raises(StageIncompleteError, match="matches"):
        _run(tmp_path)
    assert not (tmp_path / "out").exists()


def test_the_stub_is_not_secretly_doing_the_work(tmp_path, monkeypatch):
    """Non-vacuity: if the pipeline ignored `measure` entirely, every test above would still pass."""
    sentinel = {**_FAKE["idsse"], "n_flip_true": 999999}
    _stub_measure(monkeypatch, lambda item, **_kw: dict(sentinel))
    record, _ctx = _run(tmp_path)
    assert record["skillcorner"]["n_flip_true"] == 999999
    assert record["idsse"]["n_flip_true"] == 999999


def test_the_unit_frame_is_ONE_ROW_per_provider(tmp_path, monkeypatch):
    """ADR-052 D7: the work -> tidy frame contract. A multi-row frame would put two blocks under one provider."""
    from scripts._stages import done_results

    _stub_measure(monkeypatch)
    _record, ctx = _run(tmp_path)
    units = done_results(ctx, "matches")
    assert len(units) == 2, f"expected one unit per provider, found {len(units)}"
    for key, frame in units.items():
        assert len(frame) == 1, f"{key} is not one row"


def test_the_artifact_serialises_to_json(tmp_path, monkeypatch):
    """The report writes with `json.dumps`; a numpy scalar leaking through would raise there."""
    _stub_measure(monkeypatch)
    record, _ctx = _run(tmp_path)
    reparsed = json.loads(json.dumps(record))
    assert reparsed["idsse"]["flip_true_fraction"] == pytest.approx(0.5267791636096845)


def test_a_LOAD_failure_RAISES_rather_than_becoming_artifact_DATA(tmp_path, monkeypatch):
    """The failure that actually happens -- a unit that cannot load -- through the unit's load.

    The load lives in the unit, not inside `measure`, so a load failure is a RECORDED failure that stops the report.
    `measure` used to load itself and catch `Exception`, returning an error dict that was written as a healthy
    shard, and the main would have written `{"skillcorner": {"error": ...}}` over the committed artifact.
    """
    import scripts._driver_sources as sources

    _stub_measure(monkeypatch)

    def _boom(*_a, **_k):
        raise RuntimeError("the staged unit is unreadable")

    monkeypatch.setattr(sources, "staged_load", _boom)
    with pytest.raises(StageIncompleteError, match="matches"):
        _run(tmp_path)


def test_a_failed_provider_leaves_NO_done_unit_so_a_resume_REDOES_it(tmp_path, monkeypatch):
    """The ADR-052 property the old swallow inverted: a failure must not be memoized as done."""
    import scripts._driver_sources as sources

    calls: list[str] = []
    _stub_measure(monkeypatch, lambda item, **_kw: (calls.append(item.provider), dict(_FAKE[item.provider]))[1])
    real, state = sources.staged_load, {"fail": True}

    def _flaky(data_root, dataset, ref, **kw):
        if ref.provider == "skillcorner" and state["fail"]:
            raise RuntimeError("transient blip")
        return real(data_root, dataset, ref, **kw)

    monkeypatch.setattr(sources, "staged_load", _flaky)
    with pytest.raises(StageIncompleteError):
        _run(tmp_path)
    assert calls == ["idsse"], "the failed provider was measured"
    state["fail"], calls[:] = False, []
    record, _ctx = _run(tmp_path)
    assert calls == ["skillcorner"], "a resume did not redo exactly the failed provider"
    assert set(record) == {"_provenance", "skillcorner", "idsse"}


def test_a_DIFFERENT_commit_does_not_reuse_the_previous_runs_units(tmp_path, monkeypatch):
    """The code identity is in every stage token, and it is load-bearing rather than decorative.

    This driver's entire subject is that the CODE differs between its two sides. A token capturing no code would let
    two runs at different commits share a generation: the second would silently REUSE the first's units while
    stamping its own `run_commit` into the artifact -- the false-provenance failure this driver exists to prevent.

    Both directions are asserted: the same commit must still RESUME (or adopting the seam bought nothing), and a
    different commit must re-measure.
    """
    seen: list[str] = []
    _stub_measure(monkeypatch, lambda item, **_kw: (seen.append(item.provider), dict(_FAKE[item.provider]))[1])
    at_a = {**PROV, "commit": "a" * 40, "code_identity": "a" * 40}
    at_b = {**PROV, "commit": "b" * 40, "code_identity": "b" * 40}

    _run(tmp_path, label="postfix", prov=at_a)
    seen.clear()
    _run(tmp_path, label="postfix", prov=at_a)
    assert seen == [], "same commit should have resumed from the units"
    _run(tmp_path, label="postfix", prov=at_b)
    assert sorted(seen) == ["idsse", "skillcorner"], "a different commit reused stale units"


def test_a_CAPPED_run_REFUSES_before_any_corpus_work(tmp_path, monkeypatch):
    """`--tracking-limit` without `--allow-capped-overwrite` must abort BEFORE any corpus work.

    The committed artifacts are full-frame measurements that everything cites; a cap DEPRESSES
    `flip_true_fraction`, so a capped run landing where they live would replace them with lower bounds.
    `tracking_limit` is recorded either way, so this is not about hiding the cap -- it is about not silently
    overwriting the cited values with weaker ones.

    The refusal is asserted to happen BEFORE `measure()` is ever called: it originally sat after the corpus pass, so
    an operator paid for the whole pass and was refused afterwards.
    """
    called: list[str] = []
    _stub_measure(monkeypatch, lambda item, **_kw: (called.append(item.provider), dict(_FAKE[item.provider]))[1])
    with pytest.raises(SystemExit, match="CAPPED measurement"):
        _run(tmp_path, "--tracking-limit", "3000")
    assert called == [], "the corpus pass ran before the refusal"


def test_an_UNCAPPED_run_is_not_refused(tmp_path, monkeypatch):
    """Non-vacuity: the guard must gate on the CAP."""
    _stub_measure(monkeypatch)
    record, _ctx = _run(tmp_path)
    assert record["_provenance"]["tracking_limit"] is None
