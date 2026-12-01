"""The storage plan and the delete check (refit 4.144.0).

`python -m scripts.hf_jobs.storage_budget` reads the namespace's current private use (`preflight.check_storage`'s
count), adds the planned datasets, subtracts the planned deletes, and refuses a plan over the limit less the headroom.
``--check-deletes`` checks each repository against this cycle's pinned inputs (the current lock and the calibration
pin): a pinned repository stops the delete; a repository only an old-cycle lock names may go. Fakes only."""

from __future__ import annotations

import json
import pathlib
import types

import pytest

from scripts.hf_jobs import storage_budget as S

_GB = 1_000_000_000
_FIVE = (
    "karstenskyt/hf-refit-tc3",
    "karstenskyt/hf-refit-xcross-probe",
    "karstenskyt/hf-refit-xshot187-26a2c33",
    "karstenskyt/hf-refit-tc3-26a2c33",
    "karstenskyt/hf-refit-xcross-probe-26a2c33",
)


class _Api:
    """Two buckets and three private datasets of one org, plus one public dataset (never counted)."""

    def list_buckets(self, org):
        return [
            types.SimpleNamespace(id=f"{org}/scratch", size=10 * _GB),
            types.SimpleNamespace(id=f"{org}/b2", size=5 * _GB),
        ]

    def list_datasets(self, author):
        ids = (*_FIVE[:2], f"{author}/hf-refit-xshot187")
        return [types.SimpleNamespace(id=i, private=True) for i in ids] + [
            types.SimpleNamespace(id=f"{author}/public", private=False)
        ]

    def list_models(self, author):
        return []

    def dataset_info(self, repo_id, expand=None):
        return types.SimpleNamespace(used_storage={_FIVE[0]: 16 * _GB, _FIVE[1]: 1 * _GB}.get(repo_id, 20 * _GB))

    model_info = dataset_info


def test_storage_budget_adds_planned_datasets_and_subtracts_deletes():
    plan = S.plan(_Api(), org="karstenskyt", add={"tracking_corpus": 43 * _GB}, delete=[_FIVE[0]])
    assert plan.used == (10 + 5 + 16 + 1 + 20) * _GB
    assert plan.total == plan.used + 43 * _GB - 16 * _GB


def test_storage_budget_refuses_a_plan_over_the_limit(capsys):
    rc = S.main(
        ["--bucket", "karstenskyt/hf-refit-scratch", "--limit-bytes", str(60 * _GB), "--headroom-bytes", str(20 * _GB),
         "--add", f"tracking_corpus={43 * _GB}"],
        api=_Api(),
    )  # fmt: skip
    assert rc == 1 and "over the limit" in capsys.readouterr().out


def test_storage_budget_refuses_a_delete_of_an_unknown_repo():
    with pytest.raises(ValueError, match="karstenskyt/no-such-repo"):
        S.plan(_Api(), org="karstenskyt", add={}, delete=["karstenskyt/no-such-repo"])


def test_delete_check_on_the_four_old_locks():
    """Each of the five is named only by old-cycle locks; the cycle's own pins stop a delete."""
    old = json.loads(pathlib.Path("tests/fixtures/old_dataset_locks.json").read_text(encoding="utf-8"))
    named = {r for repos in old.values() for r in repos}
    assert set(_FIVE) <= named  # each of the five is a locked input of an old-cycle run
    assert S.delete_check(_FIVE, S.cycle_pins()) == []
    stops = S.delete_check(
        ["karstenskyt/hf-refit-xshot187", *(r for r in old["d6bb375b"] if r.endswith("-8d96d36"))], S.cycle_pins()
    )
    assert len(stops) == 4 and all("pinned" in s for s in stops)
    assert S.main(["--check-deletes", *_FIVE]) == 0
    assert S.main(["--check-deletes", *_FIVE, "karstenskyt/hf-refit-xshot187"]) == 1


def test_delete_check_matches_full_ids_exactly():
    pins = {"karstenskyt/hf-refit-tc3-8d96d36": "datasets.lock.json:tc3"}
    assert S.delete_check(["karstenskyt/hf-refit-tc3"], pins) == []
    assert S.delete_check(["karstenskyt/hf-refit-tc3-8d96d36"], pins) != []


def test_delete_check_refuses_an_absent_pin_source(monkeypatch, tmp_path, capsys):
    """No calibration pin, or a lock that names no repository: exit 1 before any delete."""
    monkeypatch.setattr(S, "_CALIBRATION", tmp_path / "calibration.toml")  # absent
    assert S.main(["--check-deletes", _FIVE[0]]) == 1
    assert "calibration.toml is absent" in capsys.readouterr().out
    (tmp_path / "calibration.toml").write_text('job = "xshot_occurrence"\n', encoding="utf-8")  # no dataset pin
    assert S.main(["--check-deletes", _FIVE[0]]) == 1
    assert "names no dataset" in capsys.readouterr().out
    monkeypatch.undo()
    # a lock that names no repository
    monkeypatch.setattr(S, "_lock_entries", lambda _path: {"tc3": {"kind": "flat_tc3"}})
    assert S.main(["--check-deletes", _FIVE[0]]) == 1
    assert "datasets.lock.json:tc3 names no repository" in capsys.readouterr().out


def test_delete_check_names_the_source_of_each_pin(capsys):
    pins = S.cycle_pins()
    assert pins["karstenskyt/hf-refit-xshot187"] == "calibration.toml@b6013d0f0749fb511379724d2e276f1dc29135e4"
    assert pins["karstenskyt/hf-refit-tc3-8d96d36"] == "datasets.lock.json:tc3"
    assert S.main(["--check-deletes", "karstenskyt/hf-refit-xshot187", "karstenskyt/hf-refit-tc3-8d96d36"]) == 1
    out = capsys.readouterr().out
    assert "karstenskyt/hf-refit-xshot187: pinned by calibration.toml@b6013d0f" in out
    assert "karstenskyt/hf-refit-tc3-8d96d36: pinned by datasets.lock.json:tc3" in out


def test_cycle_campaigns_use_the_o57_namespace_and_limit():
    from scripts._toml import load_toml

    files = sorted(pathlib.Path("scripts/hf_jobs/campaigns").glob("*.toml"))
    assert {"cycle1.toml", "tf46_refit.toml"} <= {f.name for f in files}
    for f in files:
        c = load_toml(f)["campaign"]
        assert c["bucket"].startswith("karstenskyt/"), f"{f.name}: bucket {c['bucket']}"
        assert int(c["storage_limit_bytes"]) == 1_000_000_000_000, f"{f.name}: {c['storage_limit_bytes']}"
