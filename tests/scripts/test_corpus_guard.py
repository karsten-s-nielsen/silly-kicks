"""G1 corpus guard + corpus identity + reproducibility helpers (combined-cycle-completion spec 5, 0.11)."""

import json
import pathlib

import pytest

from scripts._corpus import (
    BUNDLED_PUBLIC_ARM,
    RAW_REDISTRIBUTABLE,
    bundled_public_arm_pairs,
    rehydrate_public_corpus_ids,
    requested_is_all_public,
)
from scripts._corpus_identity import (
    check_expected_variant,
    check_shipped_variant,
    corpus_identity,
    match_id_pairs,
    reproducibility,
)


def test_bundled_public_arm_is_the_original_17_inside_the_registered_public_corpus():
    assert len(BUNDLED_PUBLIC_ARM["skillcorner"]) == 10
    assert len(BUNDLED_PUBLIC_ARM["idsse"]) == 7
    for prov, ids in BUNDLED_PUBLIC_ARM.items():
        assert set(ids) <= RAW_REDISTRIBUTABLE[prov]
    # 1874553 is one of the ten SkillCorner ids added on 2026-09-10 (ce0401a) -- not in the bundled arm
    assert "1874553" in RAW_REDISTRIBUTABLE["skillcorner"]
    assert "1874553" not in BUNDLED_PUBLIC_ARM["skillcorner"]
    assert set(BUNDLED_PUBLIC_ARM["idsse"]) == RAW_REDISTRIBUTABLE["idsse"]


def test_gk_completion_keeps_its_own_pin():
    """gk_completion is not refit in this cycle: its training set is its own pin, the 10 SkillCorner ids it was
    trained on, so the move of ``BUNDLED_PUBLIC_ARM`` to the refit arm does not move it."""
    from scripts._corpus import GK_COMPLETION_PUBLIC_ARM

    assert GK_COMPLETION_PUBLIC_ARM == (
        "1886347",
        "1899585",
        "1925299",
        "1953632",
        "1996435",
        "2006229",
        "2011166",
        "2013725",
        "2015213",
        "2017461",
    )
    assert set(GK_COMPLETION_PUBLIC_ARM) <= RAW_REDISTRIBUTABLE["skillcorner"]


def test_bundled_public_arm_pairs_shape():
    pairs = bundled_public_arm_pairs()
    assert len(pairs) == 17
    assert pairs == sorted(pairs)
    assert ["skillcorner", "1886347"] in pairs
    assert ["idsse", "DFL-MAT-J03WMX"] in pairs
    assert bundled_public_arm_pairs(("skillcorner",)) == [
        ["skillcorner", m] for m in sorted(BUNDLED_PUBLIC_ARM["skillcorner"])
    ]


def test_match_id_pairs_dedups_sorts_and_stringifies():
    assert match_id_pairs(["sk", "sk", "id"], [2, 2, "a"]) == [["id", "a"], ["sk", "2"]]


@pytest.mark.parametrize(
    ("pairs", "vis", "want"),
    [
        ([], {}, False),  # an empty request is never public
        ([("sk", "1")], {("sk", "1"): "public"}, True),
        ([("sk", "1"), ("sk", "2")], {("sk", "1"): "public", ("sk", "2"): "private"}, False),
        ([("sk", "1")], {}, False),  # absent from the manifest -> restricted (fail-closed)
    ],
)
def test_requested_is_all_public(pairs, vis, want):
    assert requested_is_all_public(pairs, vis) is want


def test_check_expected_variant_public_refuses_a_restricted_request():
    with pytest.raises(SystemExit, match="non-public"):
        check_expected_variant("public", all_public=False)


@pytest.mark.parametrize(
    ("expected", "all_public"), [(None, False), ("public", True), ("sc_extended", False), ("full", False)]
)
def test_check_expected_variant_passes(expected, all_public):
    check_expected_variant(expected, all_public=all_public)


def test_check_shipped_variant():
    check_shipped_variant(None, "sc_extended")
    check_shipped_variant("public", "public")
    with pytest.raises(SystemExit, match="would ship 'sc_extended'"):
        check_shipped_variant("public", "sc_extended")


def test_corpus_identity_records_ids_only_for_an_all_public_corpus():
    pub = corpus_identity(["sk", "sk"], ["1", "2"], all_public=True)
    assert pub == {"corpus_match_ids": [["sk", "1"], ["sk", "2"]]}
    restricted = corpus_identity(["sk", "sk"], ["1", "999"], all_public=False)
    assert set(restricted) == {"corpus_match_ids_sha256", "corpus_n_matches"}
    assert restricted["corpus_n_matches"] == 2
    assert "999" not in str(restricted)  # no id leaks into a restricted artifact
    # the digest is a function of the identity, so two runs on one corpus agree and different corpora differ
    assert corpus_identity(["sk"], ["999"], all_public=False) != restricted
    assert corpus_identity(["sk", "sk"], ["999", "1"], all_public=False) == restricted


def test_rehydrate_public_corpus_ids_replaces_the_digest_with_canonical_pairs():
    # A visibility-blind trainer artifact carries the DIGEST, not the ids (ADR-123 Amendment B). The
    # off-HF adoption seam rehydrates the canonical public ids, in place of the digest, position-preserved.
    blind = {
        "shipped_variant": "public",
        "providers": ["idsse", "skillcorner"],
        "corpus_match_ids_sha256": "7f8151127456de5a9152cd8bdbb92b9277159557769d180dcfbd7e74f5d076db",
        "corpus_n_matches": 17,
        "reproducibility": "public",
    }
    out = rehydrate_public_corpus_ids(blind)
    assert out["corpus_match_ids"] == bundled_public_arm_pairs()
    assert "corpus_match_ids_sha256" not in out and "corpus_n_matches" not in out
    assert list(out).index("corpus_match_ids") == list(blind).index("corpus_match_ids_sha256")  # in place
    assert blind.get("corpus_match_ids") is None  # input not mutated
    assert rehydrate_public_corpus_ids(out) == out  # idempotent on an already-canonical bundle


def test_rehydrate_public_corpus_ids_refuses_a_non_pinned_corpus():
    # A different count (e.g. the widened ADR-132 public arm) or different providers is refused,
    # never silently relabelled as the pinned public arm.
    with pytest.raises(ValueError, match="pinned public arm"):
        rehydrate_public_corpus_ids({"corpus_n_matches": 25, "providers": ["idsse", "skillcorner"]})
    with pytest.raises(ValueError, match="pinned public providers"):
        rehydrate_public_corpus_ids({"corpus_n_matches": 17, "providers": ["idsse", "skillcorner", "statsbomb"]})


def test_committed_xshot_bundles_carry_the_canonical_public_corpus_ids():
    # The adopted wheel bundles must carry the explicit canonical public ids (the output of the seam) --
    # the corpus-policy gate's value, asserted here co-located with the seam that produces it.
    root = pathlib.Path("silly_kicks/tracking")
    for d in ("_xshot_weights/default", "_xshot_weights/position_only"):
        m = json.loads((root / d / "metrics.json").read_text(encoding="utf-8"))
        assert m["corpus_match_ids"] == bundled_public_arm_pairs(), d


def test_reproducibility_public_and_restricted():
    assert reproducibility("public", ["idsse", "skillcorner"]) == {"reproducibility": "public"}
    r = reproducibility("sc_extended", ["skillcorner"], training_commit="abc1234")
    assert r["reproducibility"] == "restricted"
    assert "abc1234" in r["reproducibility_note"] and "skillcorner" in r["reproducibility_note"]
    assert len(r["reproducibility_note"]) > 20  # the ADR-067 M4 test's floor


def test_in_job_trainers_record_the_corpus_digest():
    """HFU spec 17.2 (owner 2026-11-09: digest only): every `corpus_identity` call of an in-job trainer (scripts/train_*
    and scripts/_two_arm_trainer.py) passes the literal `all_public=False`; `adopt` rehydrates the public ids."""
    import ast
    import pathlib

    calls = []
    for path in [*sorted(pathlib.Path("scripts").glob("train_*.py")), pathlib.Path("scripts/_two_arm_trainer.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name == "corpus_identity":
                flag = next((k.value for k in node.keywords if k.arg == "all_public"), None)
                calls.append((path.name, isinstance(flag, ast.Constant) and flag.value is False))
    assert ("_two_arm_trainer.py", True) in calls and all(ok for _, ok in calls), calls


# ---- HFU spec 18.6: canonical probe match ids ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "mid", "want"),
    [
        ("gradientsports", "gradientsports-10502", "10502"),  # the staged per-game name
        ("sportec", "idsse-DFL-MAT-J03WMX", "DFL-MAT-J03WMX"),  # the stem provider is the identity
        ("idsse", "DFL-MAT-J03WMX", "DFL-MAT-J03WMX"),  # already canonical, dashed
        ("gradientsports", "10502", "10502"),  # already canonical
        ("skillcorner", "skillcorner", "skillcorner"),  # a name with no game stays
    ],
)
def test_canonical_match_id(provider, mid, want):
    from scripts._corpus_identity import canonical_match_id

    assert canonical_match_id(provider, mid) == want


def test_every_probe_unit_canonicalizes_to_a_bare_game_id():
    from scripts._corpus_identity import canonical_match_id
    from scripts.hf_jobs.datasets import staged_units

    for u in staged_units("xcross_probe"):
        got = canonical_match_id(u["source_provider"], u["game"])
        assert not got.startswith(f"{u['source_provider']}-"), (u, got)


_PERGAME = {
    "probe_sample_matches": [["gradientsports", "gradientsports-10502"], ["gradientsports", "gradientsports-10503"]],
    "probe_sample_in_training_folds": {"gradientsports-10502": False, "gradientsports-10503": True},
    "auc": 0.5,
}
_CANONICAL = {
    "probe_sample_matches": [["gradientsports", "10502"], ["gradientsports", "10503"]],
    "probe_sample_in_training_folds": {"10502": False, "10503": True},
    "auc": 0.5,
}


def test_canonical_probe_ids_maps_the_launch7_form_to_the_committed_form():
    import copy

    from scripts._corpus_identity import canonical_probe_ids

    src = copy.deepcopy(_PERGAME)
    assert canonical_probe_ids(src) == _CANONICAL
    assert src == _PERGAME  # the input is not mutated


def test_canonical_probe_ids_keeps_a_canonical_or_probe_free_metrics():
    from scripts._corpus_identity import canonical_probe_ids

    assert canonical_probe_ids(_CANONICAL) == _CANONICAL
    dashed = {
        "probe_sample_matches": [["idsse", "DFL-MAT-J03WMX"]],
        "probe_sample_in_training_folds": {"DFL-MAT-J03WMX": 1},
    }
    assert canonical_probe_ids(dashed) == dashed
    assert canonical_probe_ids({"auc": 0.5}) == {"auc": 0.5}
