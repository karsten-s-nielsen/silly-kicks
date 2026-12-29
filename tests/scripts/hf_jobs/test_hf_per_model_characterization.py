"""Characterization of the HF job modules' per-model behaviour (cycle 3a, Task 7; spec 4.2, Review Focus 2).

Cycle 3a moves the per-model code of ``registry.py``, ``headtohead.py``, ``adopt.py``, ``campaign.py`` and
``manifest.py`` into each trainer's ``ADAPTER``. Each test here pins what those modules give for each model today, on
a fixed toy input, so the move must keep it:

- the head-to-head scorer's paired metric on the model's synthetic bundle (the committed model as both operands);
- the registry spec (a digest of every field);
- the model class that ``adopt`` resolves and loads;
- the integrity families (ADR-126);
- the eval route of ``build_eval`` for each certification;
- the instances of each committed campaign (the receiver's visibility parameters are in its job's arguments);
- the rows of each mirror card.

The values were measured on ``cd0e2bbe``, on pandas 2.3.3 and 3.1.2 (equal). A new fit of a bundled model moves its
scorer value alone: ghost_gk has the value of the 4.165.0 fit, the outfield ghost and the keeper retention have those of
the 4.166.0 fit, and expected success and pass completion have those of the 4.161.0 fit.
The rows of the ghost_gk cards hold the count of the training rows with an estimated keeper since 4.160.0, and the rows
of both ghosts hold the rows left out because an action has no time since 4.164.0. Each test was shown to fail against a
mutant of the line that it pins.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import pathlib

import pytest

from scripts.hf_jobs import adopt, campaign, headtohead, manifest
from scripts.hf_jobs import registry as reg

REPO = pathlib.Path(__file__).resolve().parents[3]

#: The scorer's paired output on ``synthetic_bundle`` with the committed model as both operands.
_SCORER: dict[str, dict[str, float]] = {
    "ghost_gk": {"committed_cv_mae_euclidean": 29.7042261638605, "fresh_cv_mae_euclidean": 29.7042261638605},
    "ghost_outfield": {"committed_cv_mae": 3.5423619507012374, "fresh_cv_mae": 3.5423619507012374},
    "gk_retention": {"committed_ece": 0.028306469225197195, "fresh_ece": 0.028306469225197195},
    "match_outcome_dependence": {"committed_log_loss": 0.4521085291403213, "fresh_log_loss": 0.4521085291403213},
    "pass_completion": {"committed_ece": 0.2967759347108141, "fresh_ece": 0.2967759347108141},
    "receiver_model": {"committed_top1": 0.0, "fresh_top1": 0.0},
    "win_probability": {"committed_ece": 0.2892921001134723, "fresh_ece": 0.2892921001134723},
    "xcross_attempt": {"committed_pr_auc": 1.0, "fresh_pr_auc": 1.0},
    "xshot_occurrence": {"committed_pr_auc": 1.0, "fresh_pr_auc": 1.0},
    "xsuccess": {"committed_ece": 0.061370085924863774, "fresh_ece": 0.061370085924863774},
}
#: sha256 of each spec's fields (``_spec_digest``).
_SPEC: dict[str, str] = {
    "ghost_gk": "af406c474ca30bd8af620594ac66fec7111782c81be9511a4b9bda5f44653142",
    "ghost_outfield": "d11c28779fc089989e6cd89e75f1c3faed22aaf9b1a61befb512f2df245dafa1",
    "gk_retention": "be279497a622f8f8f446a6b69d1688d932432394479370aeb7a19c33876c3ec6",
    "match_outcome_dependence": "865bae4e2fd0ca269d763bd4702300898851dc415714526a00fa1440a51eeabb",
    "pass_completion": "a9b0da2da2f9ee2f3dfa4907137c83c1efeac6644ae32082f8d240be0a5663c4",
    "receiver_model": "85265ecd3b099a0a17938b9bad9169779e80972360b22e3e6624ae4037b925e9",
    "win_probability": "25a7db6ffb7fe24474388e423c909e211818a47bd0accb0ae1befa97ea1c6de1",
    "xcross_attempt": "d03665ac82e1f3efe83c8d207b967b657d5a6337cc18ce625b089c9015a983b5",
    "xshot_occurrence": "6aa20058e4125dd617858891233a6fac4e3bfd772f3a2b61bacde4945315c82d",
    "xsuccess": "a760c75e10920c7fd5f8a8c0add55513111f63639ded926a38806e44911d76ff",
}
#: The class that ``adopt`` loads, by its defining module (a public path resolves to the same object).
_LOADER: dict[str, str] = {
    "ghost_gk": "silly_kicks.tracking._ghost_gk.GhostGkModel",
    "ghost_outfield": "silly_kicks.tracking._ghost_outfield.GhostOutfieldModel",
    "gk_retention": "silly_kicks.xtgk._retention.GkRetentionModel",
    "match_outcome_dependence": "silly_kicks.match_outcome._dependence.DependenceModel",
    "pass_completion": "silly_kicks.expected_passing._model.PassCompletionModel",
    "receiver_model": "silly_kicks.tracking._receiver.ReceiverModel",
    "win_probability": "silly_kicks.win_probability._model.WinProbabilityModel",
    "xcross_attempt": "silly_kicks.tracking._xcross_attempt.XCrossAttemptModel",
    "xshot_occurrence": "silly_kicks.tracking._xshot_occurrence.XShotOccurrenceModel",
    "xsuccess": "silly_kicks.xsuccess._model.XSuccessModel",
}
_INTEGRITY = frozenset({"xcross_attempt", "xshot_occurrence"})
#: The models whose public eval reads StatsBomb open data; the others score their own extract rows (public) and
#: have an owner eval over the staged corpus.
_OPEN_DATA = frozenset({"match_outcome_dependence", "pass_completion", "win_probability", "xsuccess"})
#: sha256 of ``repr(campaign.instances(<campaign>, "0" * 40))`` for each committed campaign.
_CAMPAIGN: dict[str, str] = {
    "cycle1.toml": "0363fa93052e256a4613f91fc526ef56812b5d8ce5b03d81c0147c00ecca09c5",
    "cycle6_refit.toml": "0d9f72dbf553fece6e57d28a89d88f6235a4522709f2c5a1d0330923c0d18e57",
    "exact_filter_refit.toml": "9fb9c0cf4bb0e50696b59997fbcdfbe8f056a917f2535555a369ef9f97340eea",
    "keeper_save_refit.toml": "ac9735d6d2e318c854b568fe55a84c75543a07e707697a73a4554917c5fb6e6e",
    "no_time_refit.toml": "d603b21a26dc5629306c495d0abbcea31d07bbb6c1f4f218f4b00661a6b1917e",
    "tf46_refit.toml": "0bf8aef58777411620e9237049b55f1a2fb1560b8becd0caad19a9131256798d",
    "xg_fit.toml": "dcff03ff961d85719004e0a4c4451017893e1eca5cac3400e2d9ae5f1bced377",
}
#: sha256 of ``repr(manifest.table_rows(a))`` for the first manifest artifact of each mirrored model.
_CARD_ROWS: dict[str, str] = {
    "ghost_gk": "9bbcb0822fd69e4206e1b2de08650a90efd74186b02b9de939ad25943ecdb73f",
    "ghost_outfield": "80f082e8e34c0baa6f3bc8f80d96fd44986a92d8223f239b6dfd638a22b4eb4d",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _spec_digest(spec) -> str:
    return _sha(json.dumps(dataclasses.asdict(spec), sort_keys=True, default=repr))


@pytest.mark.parametrize("name", sorted(_SCORER))
def test_the_scorer_output_is_pinned(name: str) -> None:
    committed = REPO / "silly_kicks" / reg.get(name).weights_paths[0]
    scorer = headtohead.scorer_for(name)
    assert scorer is not None, name
    got = scorer(committed, committed, headtohead.synthetic_bundle(name, committed))
    assert got == pytest.approx(_SCORER[name], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("name", sorted(_SPEC))
def test_the_registry_spec_is_pinned(name: str) -> None:
    assert _spec_digest(reg.spec_for(name)) == _SPEC[name]


@pytest.mark.parametrize("name", sorted(_LOADER))
def test_adopt_loads_the_pinned_model_class(name: str) -> None:
    module, _, cls = adopt.loader_for(name).partition(":")
    obj = getattr(importlib.import_module(module), cls)
    assert f"{obj.__module__}.{obj.__qualname__}" == _LOADER[name]
    assert callable(obj.load)


def test_the_integrity_families_are_pinned() -> None:
    assert {name for name in _LOADER if adopt.integrity_family(name)} == _INTEGRITY


@pytest.mark.parametrize("name", sorted(_LOADER))
def test_the_eval_routes_are_pinned(name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_open_data() -> None:
        raise headtohead.EvalDataUnavailableError("statsbombpy unavailable (characterization)")

    monkeypatch.setattr(headtohead, "_require_statsbombpy", _no_open_data)

    def _message(corpus_dir: pathlib.Path | None, certification: str) -> str:
        with pytest.raises(headtohead.EvalDataUnavailableError) as raised:
            headtohead.build_eval(name, corpus_dir, certification=certification)
        return str(raised.value)

    public, owner_empty = _message(None, "public"), _message(tmp_path, "owner")
    assert _message(None, "owner").startswith("owner-tier head-to-head eval needs the staged corpus")
    if name in _OPEN_DATA:
        assert public == "statsbombpy unavailable (characterization)"
        assert owner_empty.startswith(f"{name}: owner-tier eval follows the verified ghost_gk pattern")
    else:
        assert public.startswith(f"{name}: a public head-to-head of a staged-corpus trainer reads --eval-rows")
        assert owner_empty.startswith("no frame shards under ")


@pytest.mark.parametrize("toml", sorted(_CAMPAIGN))
def test_the_campaign_instances_are_pinned(toml: str) -> None:
    path = REPO / "scripts" / "hf_jobs" / "campaigns" / toml
    assert _sha(repr(campaign.instances(campaign.load_campaign(path), "0" * 40))) == _CAMPAIGN[toml]


def test_the_mirror_card_rows_are_pinned() -> None:
    first: dict[str, str] = {}
    for artifact in manifest.load().artifacts.values():
        if artifact.job in _CARD_ROWS and artifact.job not in first:
            first[artifact.job] = _sha(repr(manifest.table_rows(artifact)))
    assert first == _CARD_ROWS
