"""CI-safe tests for scripts/validate_xs_probe.py:
- the pure helpers (re_gate, _render, _files) on a synthetic two-variant metrics dict;
- the pipeline ORCHESTRATION (refit 4.144.0: an ADR-128 pipeline) through the in-process stage harness on a tiny
  staged corpus with the engine monkeypatched -- so the per-match units, per-variant delta pooling, per_match
  accumulation, resume and the empty-corpus refusal are covered by CI, not first exercised by the expensive owner
  run. No network.

tests/scripts/ has NO __init__.py on purpose (it mirrors the sibling script tests): adding one makes
it a package that shadows the top-level `scripts` namespace and breaks `import scripts.<x>` elsewhere.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pandas as pd
import pytest

import scripts.validate_xs_probe as mod
from tests.scripts._stage_harness import stage_declares


def _fake_probe(verdict="fail"):
    return {
        "verdict": verdict,
        "n_frames_used": 123,
        "gated_band_median": 0.003,
        "nearest_def_median": 0.0006,
        "placebo_p95": 0.02,
        "gated_band_n": 150,
        "gated_band_zero_fraction": 0.1,
        "off_pitch_control_fraction": 0.0,
        "dose_response_rho": 0.4,
        "dose_response_p": 0.03,
    }


def _fake_metrics(v1_verdict="no_valid_placebo", v2_verdict="pass"):
    return {
        "arm": "xs",
        "variants": {
            "v1": {
                "probe": _fake_probe(v1_verdict),
                "regate_verdict": "unmeasurable_at_dose",
                "rule_constants": {"ratio": 2.0, "min_band_n": 100},
            },
            "v2": {
                "probe": {
                    **_fake_probe(v2_verdict),
                    "attacker_diag_p95": 0.05,
                    "rule": "xs-dose-banded-v2",
                    "placebo_pool": "model_relevant_def",
                },
                "regate_verdict": "joins_with_caveat",
                "rule_constants": {"ratio": 2.0, "min_band_n": 100, "placebo_pool": "model_relevant_def"},
            },
        },
        "entanglement": "inside_band",
        "reconciliation": {
            "total_targets": 200,
            "n_frames_used": 123,
            "n_distinct_games": 40,
            "gated_band_n": 150,
            "targets_to_used_drop_frac": 0.385,
        },
        "corpus": {"n_matches": 5, "match_ids": ["a"] * 5},
        "per_match": [],
        "seed": 42,
        "tracking_limit": None,
        "rng_discipline": "per-match placebo streams",
        "lock_commit": "1abc",
        "run_commit": "deadbeef",
    }


def test_re_gate_maps_fail_inside_band_to_gated_clean_fail():
    # Surfaces the real regate_verdict mapping; if it differs, the report wording must follow it.
    assert mod.re_gate("fail", "inside_band") == "gated_clean_fail"


def test_render_shows_both_variants_and_the_lock_commit():
    out = mod._render(_fake_metrics(v1_verdict="no_valid_placebo", v2_verdict="pass"))
    assert "v1" in out and "v2" in out
    assert "no_valid_placebo" in out and "pass" in out
    assert "re-gate" in out.lower()
    assert "reconciliation" in out.lower()
    assert "1abc" in out  # lock commit is auditable in the report


def test_render_shows_na_on_unmeasurable_branch():
    # The early-return branch omits the prongs; they must render "n/a", not "None".
    m = _fake_metrics(v2_verdict="unmeasurable_at_dose")
    for k in ("gated_band_median", "nearest_def_median", "placebo_p95", "dose_response_rho", "dose_response_p"):
        m["variants"]["v2"]["probe"][k] = None
    out = mod._render(m)
    assert "n/a (unmeasurable)" in out


def test_files_holds_both_outputs():
    files = mod._files(_fake_metrics())
    assert set(files) == {"metrics.json", "report.md"}
    assert json.loads(files["metrics.json"])["arm"] == "xs"
    assert files["report.md"].decode("utf-8").startswith("# TF-19")


class _FakeReport:
    n_frames_in = 1
    n_frames_scored = 1
    drop_reasons: ClassVar[dict] = {}


def _fake_deltas(game_id):
    # minimal tidy-deltas shape: two gk rows so pooling across matches is observable
    return pd.DataFrame(
        {
            "game_id": [game_id, game_id],
            "period_id": [1, 1],
            "frame_id": [10, 20],
            "actor_role": ["gk", "gk"],
            "replicate": [0, 0],
            "displacement_m": [2.5, 3.0],
            "delta_p": [0.01, 0.02],
            "ghost_clamped": [False, False],
            "ghost_out_of_box": [False, False],
            "moved_off_pitch": [False, False],
        }
    )


def _patch_engine(monkeypatch, *, calls=None):
    """The gkdv engine and the probe evaluator replaced by fakes; ``calls`` records every match the engine builds.
    Each substitution_deltas call gets a DISTINCT game_id off an iterator (not the always-non-None targets arg), so
    pooling is observable per variant."""
    gids = iter(range(100, 200))

    def fake_build(frames, **k):
        if calls is not None:
            calls.append("build")
        return (None, pd.DataFrame(), _FakeReport())

    monkeypatch.setattr(mod.GhostGkModel, "from_variant", staticmethod(lambda v="default": object()))
    monkeypatch.setattr(mod.XShotOccurrenceModel, "from_variant", staticmethod(lambda v="default": object()))
    monkeypatch.setattr(mod, "build_ghost_frames", fake_build)
    monkeypatch.setattr(mod, "provenance_to_targets", lambda prov, **k: pd.DataFrame({"x": [0]}))
    monkeypatch.setattr(mod, "substitution_deltas", lambda *a, **k: _fake_deltas(next(gids)))
    monkeypatch.setattr(mod, "evaluate_xs_probe", lambda d: {"verdict": "unmeasurable_at_dose", "gated_band_n": 0})


def _run(tmp_path, *args, providers=("gradientsports",)):
    """The pipeline in process on a two-match staged corpus (built once per ``tmp_path``); its metrics and output."""
    from scripts._toy_corpora import build_flat_corpus, stage_homes
    from tests.scripts._stage_harness import export, run_in_process

    data = tmp_path / "data"
    if not data.exists():
        stage_homes(build_flat_corpus(data / "toytc", n_games=2, providers=providers, n_frames=4))
    ctx = run_in_process(mod.PIPELINE, ["--dataset", "toytc", *args], store=tmp_path / "store", data_root=data)
    out = export(ctx, tmp_path / "out")
    return json.loads((out / "metrics.json").read_text(encoding="utf-8")), out


def test_the_pipeline_pools_two_matches_and_scores_both_variants(monkeypatch, tmp_path):
    # 2 matches x 2 variants = 4 substitution_deltas calls.
    _patch_engine(monkeypatch)
    m, out = _run(tmp_path, "--entanglement", "inside_band", "--seed", "7", "--lock-commit", "1abc")
    assert m["corpus"]["n_matches"] == 2
    assert set(m["variants"]) == {"v1", "v2"}
    assert m["variants"]["v1"]["probe"]["verdict"] == "unmeasurable_at_dose"
    assert m["variants"]["v2"]["probe"]["verdict"] == "unmeasurable_at_dose"
    assert m["variants"]["v2"]["probe"]["placebo_pool"] == "model_relevant_def"  # v2-only enrichment
    assert m["reconciliation"]["n_distinct_games"] == 2  # one game per match: the pooling is observable
    assert m["lock_commit"] == "1abc"
    assert m["seed"] == 7 and (out / "report.md").is_file()


def test_a_single_variant_v1_run(monkeypatch, tmp_path):
    # --variant v1 runs one delta-compute per match and produces no v2 block (honest-framing guard).
    _patch_engine(monkeypatch)
    m, out = _run(tmp_path, "--variant", "v1", "--seed", "7")
    assert set(m["variants"]) == {"v1"}
    assert "The honest framing" not in (out / "report.md").read_text(encoding="utf-8")  # v2-only prose gated


def test_an_empty_corpus_is_refused(monkeypatch, tmp_path):
    """No Gradient Sports match in the staged corpus: the report unit refuses (GS-only by construction), so the run
    is incomplete rather than a cited artifact over zero matches."""
    from tests.scripts._stage_harness import StageIncompleteError

    _patch_engine(monkeypatch)
    with pytest.raises(StageIncompleteError):
        _run(tmp_path, providers=("skillcorner",))
    (failed,) = (tmp_path / "store").rglob("only.failed.json")  # the report unit, and only it, failed
    assert "no GS matches in the staged corpus" in json.loads(failed.read_text(encoding="utf-8"))["error"]


def test_a_RESUMED_probe_run_recomputes_NOTHING_and_still_reports_the_corpus(monkeypatch, tmp_path):
    """THE motivating driver: ~80 matches, 14 hours serial, one write at the end.

    Two properties in one place because they fail independently. (1) The second pass must not
    re-enter `build_ghost_frames` -- that is resume. (2) It must still report `n_matches == 2` and a
    full `per_match` block -- that is the counters sidecar, without which a resumed pass writes a
    cited artifact claiming a corpus of zero matches while every shard sits on disk beside it.
    """
    calls: list[str] = []
    _patch_engine(monkeypatch, calls=calls)
    first, _ = _run(tmp_path, "--seed", "7")
    assert calls == ["build", "build"]
    assert first["corpus"]["n_matches"] == 2

    calls.clear()
    second, _ = _run(tmp_path, "--seed", "7")
    assert calls == [], f"a resumed pass re-entered the engine for {calls}"
    assert second["corpus"]["n_matches"] == 2, "resume lost the corpus record"
    assert [m["match_id"] for m in second["per_match"]] == [m["match_id"] for m in first["per_match"]]
    assert [m["n_targets"] for m in second["per_match"]] == [m["n_targets"] for m in first["per_match"]]
    assert second["reconciliation"]["total_targets"] == first["reconciliation"]["total_targets"]


def test_per_match_drop_reasons_survive_the_flat_counter_round_trip():
    """`_merge_counters` carries ints and FLAT {str: int} dicts only, so the per-match breakdown is
    encoded on a composite key. `metrics["per_match"]` is a published field of a cited artifact --
    coarsening it corpus-wide would be a schema break, so the round trip is pinned."""
    flat = {}
    flat.update(mod._flatten_by_match("m0", {"no_gk": 3, "ball_dead": 1}))
    flat.update(mod._flatten_by_match("m1", {"no_gk": 2}))
    records = mod._per_match_records({"drop_reasons_by_match": flat, "n_targets_by_match": {"m0": 5, "m1": 0}})
    assert [r["match_id"] for r in records] == ["m0", "m1"]
    assert records[0]["drop_reasons"] == {"no_gk": 3, "ball_dead": 1}
    assert records[1]["drop_reasons"] == {"no_gk": 2}
    # A zero-target match KEEPS its record: `n_contributing` counts exactly those, and its shard is
    # empty so the combined frame cannot recover it.
    assert records[1]["n_targets"] == 0


def test_an_AMBIGUOUS_match_id_is_REFUSED_rather_than_mis_attributed():
    """The other side: a component holding the separator would split wrong and silently attribute
    one match's drop reasons to another. Same discipline as `_driver.join_key`."""
    with pytest.raises(ValueError, match="split ambiguously"):
        mod._flatten_by_match("a::b", {"no_gk": 1})


# ----------------------------------------------------------------- the research drivers: the models as a declared input
def _marked_models(root, names):
    for name in names:
        (root / name).mkdir(parents=True)
        (root / name / "metadata.json").write_text(f'{{"marked": "{name}"}}', encoding="utf-8")
    return root


def test_validate_xs_probe_reads_the_declared_models_not_the_bundled_ones(tmp_path, monkeypatch):
    seen = []

    def fake_load(kind):
        return classmethod(lambda cls, path, **kw: seen.append((kind, path)) or kind)

    monkeypatch.setattr(mod.GhostGkModel, "load", fake_load("ghost"))
    monkeypatch.setattr(mod.XShotOccurrenceModel, "load", fake_load("xshot"))
    root = _marked_models(tmp_path / "models", ("ghost_default", "xshot_default"))
    params = {"models": str(root), "models_from": None, "research_rerun": True}
    ghost, xs, dirs = mod._models(params)
    assert (ghost, xs) == ("ghost", "xshot")
    assert seen == [("ghost", root / "ghost_default"), ("xshot", root / "xshot_default")]
    contract = mod._models_contract(dirs)  # the output names the files it read
    assert contract is not None
    assert {(r["model"], r["file"]) for r in contract["models"]} == {
        ("ghost_default", "metadata.json"),
        ("xshot_default", "metadata.json"),
    }
    with pytest.raises(SystemExit, match="re-run"):  # a re-run never falls back to the bundled models
        mod._models({"models": None, "models_from": None, "research_rerun": True})


def test_validate_xs_probe_models_change_the_token(tmp_path):
    root = _marked_models(tmp_path / "models", ("ghost_default", "xshot_default"))
    stage = mod.PIPELINE.stage("matches")
    base = {"variant": "both", "match_ids_json": None, "models_from": None}
    bundled = stage_declares(stage, {**base, "models": None, "research_rerun": False})
    declared = stage_declares(stage, {**base, "models": str(root), "research_rerun": True})
    assert bundled["models"] == {"ghost_default": "bundled", "xshot_default": "bundled"}
    assert declared["models"] != bundled["models"]
    assert {"models", "models_from", "research_rerun"} <= set(stage.params)
