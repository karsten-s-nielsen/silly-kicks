"""The committed rosters of the DGX-staged datasets (refit 4.144.0).

A roster is ``{provider: [match ids]}``: the units a staging driver walks (`scripts._stage_core`, ``--roster-json``;
its generation is keyed on the roster). Each is the pining listing of its providers (`list_match_refs`), written once
on the DGX by ``python -m scripts.hf_jobs.rosters write`` into ``roster_files/<dataset>.json`` and committed: corpus ids
are readable (ADR-116). `CURRENT_CORPUS` is the cycle data audit's current corpus of each entry point (matches per
provider); `tests/scripts/test_stage_datasets.py` holds every roster to it.
"""

from __future__ import annotations

import argparse
import json
import pathlib

ROSTER_DIR = pathlib.Path(__file__).resolve().parent / "roster_files"

#: The providers of each staged dataset.
DATASET_PROVIDERS: dict[str, tuple[str, ...]] = {
    "tracking_corpus": ("gradientsports", "idsse", "skillcorner"),
    "events_corpus": ("gradientsports", "idsse", "skillcorner", "statsbomb"),
    "sb360_corpus": ("statsbomb",),
    "raw_provider": ("gradientsports", "idsse", "skillcorner"),
    "corners": ("idsse", "skillcorner", "statsbomb"),
}

_GS, _ID, _SC, _SB = "gradientsports", "idsse", "skillcorner", "statsbomb"
_ALL3 = {_SC: 895, _ID: 7, _GS: 64}

#: Each entry point's current corpus in its dataset, matches per provider (a SkillCorner tracking
#: load gives 895 of the 909 listed: the S1 geometry gate excludes 14 at load, recorded in `.excluded.json`).
CURRENT_CORPUS: dict[tuple[str, str], dict[str, int]] = {
    ("tracking_corpus", "build_gkdv_arm_values"): {_GS: 64},
    ("tracking_corpus", "build_layer2_spells"): {_GS: 64},
    ("tracking_corpus", "build_rq_pass_scores"): {_GS: 64},
    ("tracking_corpus", "build_skillcorner_s1_event_validity"): {_SC: 909},
    ("tracking_corpus", "build_tf19_instrument_responsiveness"): {_GS: 64},
    ("tracking_corpus", "build_tf56_positioning_validity"): _ALL3,
    ("tracking_corpus", "build_tf60_layer3_arm_values"): {_GS: 64},
    ("tracking_corpus", "calibrate_tracking_defaults"): _ALL3,
    ("tracking_corpus", "derive_opengoal_range"): {_GS: 64},
    ("tracking_corpus", "measure_ball_contact_validation"): _ALL3,
    ("tracking_corpus", "measure_cover_shadow_argmax_agreement"): {_GS: 4},
    ("tracking_corpus", "measure_rc4_orientation"): {_SC: 1, _ID: 1},
    ("tracking_corpus", "run_signoff_power"): {_GS: 64},
    ("tracking_corpus", "train_gk_retention"): _ALL3,
    ("tracking_corpus", "tune_structural_pass_sigma"): {_GS: 3},
    ("tracking_corpus", "validate_das_native_parity"): _ALL3,
    ("tracking_corpus", "validate_gk_decision"): {_SC: 895},
    ("tracking_corpus", "validate_shot_goalmouth_sb"): {_GS: 64},
    ("tracking_corpus", "validate_xcross_causal"): _ALL3,
    ("tracking_corpus", "validate_xs_probe"): {_GS: 64},
    ("tracking_corpus", "validate_xshot_causal"): _ALL3,
    ("events_corpus", "_pass_completion_pining"): {_SB: 327},
    ("events_corpus", "build_tf56_positioning_validity"): {_SC: 895, _ID: 7, _GS: 64},
    ("events_corpus", "build_tf60_layer3_arm_values"): {_GS: 64},
    ("events_corpus", "calibrate_tracking_defaults"): {_SC: 8, _ID: 7, _GS: 8},
    ("events_corpus", "calibrate_xt_bandwidth"): {_SC: 895, _ID: 7},
    ("events_corpus", "measure_cover_shadow_argmax_agreement"): {_GS: 4},
    ("events_corpus", "measure_gs_shot_distribution"): {_GS: 64},
    ("sb360_corpus", "validate_gk_decision"): {_SB: 327},
    ("sb360_corpus", "validate_sb360_licensed_corpus"): {_SB: 327},
    ("sb360_corpus", "validate_territorial_defense"): {_SB: 327},
    ("corners", "build_corner_routines"): {_SC: 909, _ID: 7, _SB: 327},
    ("corners", "validate_corners"): {_SC: 909, _ID: 7, _SB: 327},
    ("raw_provider", "acc_counts"): {_SC: 118},
    ("raw_provider", "acc_zero"): {_SC: 118},
    ("raw_provider", "idsse_penalty_rows_check"): {_ID: 7},
    ("raw_provider", "_tf23b_g1_dump"): {_GS: 64, _ID: 7},
    ("raw_provider", "regenerate_gs_et_native_gk"): {_GS: 1},
    ("raw_provider", "validate_gk_decision"): {_SC: 889},
    ("raw_provider", "acc_a6_12"): {_ID: 7},
    ("raw_provider", "corner_kick_check"): {_SC: 118},
    ("raw_provider", "derived_key_check"): {_SC: 118},
    ("raw_provider", "elastic_check"): {_ID: 7},
    ("raw_provider", "spec_r2_checks"): {_SC: 909},
    ("raw_provider", "order_only_corner_check"): {_SC: 909},
    ("raw_provider", "order_only_overlap"): {_SC: 909},
    ("raw_provider", "restart_release_reach"): {_SC: 909},
    ("raw_provider", "sc_penalty_check"): {_SC: 909},
    ("raw_provider", "sc_score_lag"): {_SC: 909},
    # Refit 4.144.0 (2026-11-22): the S1 producer measures the events of EVERY listed SkillCorner match, so its events
    # side reads the raw events (all 909), not the events corpus, which is staged through the admission gate that
    # reads the producer's own artifact (the data audit named `events_corpus`; "admitted": 908 of 909 today).
    ("raw_provider", "build_skillcorner_s1_event_validity"): {_SC: 909},
    # Owner ruling 2026-11-22 (refit 4.144.0): the two gk-observability probes read the PUBLIC SkillCorner
    # raw files (A-League open data, MIT; pining listing 2026-11-22: 20 public of 909).
    ("raw_provider", "gk_observability_multi"): {_SC: 20},
    ("raw_provider", "outfield_detection_probe"): {_SC: 20},
}


def roster(dataset: str) -> dict[str, list[str]]:
    """The committed roster of ``dataset`` (``{provider: [match ids]}``)."""
    return json.loads((ROSTER_DIR / f"{dataset}.json").read_text(encoding="utf-8"))


def write(token: str | None = None) -> dict[str, dict[str, int]]:
    """Write every dataset's roster from the pining listing (DGX: the token and the cache live there)."""
    from scripts._loader_pining import list_match_refs

    listed: dict[str, list[str]] = {}
    for provider in sorted({p for ps in DATASET_PROVIDERS.values() for p in ps}):
        refs = list_match_refs(providers=[provider], token=token)
        listed[provider] = sorted({str(r.match_id) for r in refs})
    ROSTER_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for dataset, providers in sorted(DATASET_PROVIDERS.items()):
        body = {p: listed[p] for p in providers}
        (ROSTER_DIR / f"{dataset}.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        counts[dataset] = {p: len(ids) for p, ids in body.items()}
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write", help="write every roster from the pining listing (DGX)")
    w.add_argument("--token", default=None)
    args = ap.parse_args(argv)
    print(json.dumps(write(args.token), indent=2))


if __name__ == "__main__":
    main()
