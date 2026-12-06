"""The dataset record names the stage of record (spec section 12, step 2).

The release refit trains on the stage of 8d96d36c (the action-time repair, ADR-135): ``tc3``, ``xshot187`` and
``xcross_probe`` in their ``-8d96d36`` repositories, at the revisions recorded when that stage was uploaded. While no
stage record (``scripts/hf_jobs/stage_provenance.json``) exists, the declarations and the lock name exactly those;
once a stage record exists, they name the repositories and revisions it records, and no ``-8d96d36`` repository.
"""

from __future__ import annotations

import json
import pathlib

from scripts.hf_jobs import datasets as D

_STAGE_RECORD = pathlib.Path("scripts/hf_jobs/stage_provenance.json")

#: The stage of record, written once: repository and revision of each dataset.
STAGE_OF_RECORD = {
    "tc3": ("karstenskyt/hf-refit-tc3-8d96d36", "21f7b425ce0e2c22977a8abb74037ec9563e44f2"),
    "xshot187": ("karstenskyt/hf-refit-xshot187-8d96d36", "cd14fd3427b7d73498dc21408760f45dfe0df789"),
    "xcross_probe": ("karstenskyt/hf-refit-xcross-probe-8d96d36", "88bb4218f78984c3bb67dbdd2e50f7f47cee6347"),
}


def test_dataset_record_is_the_stage_of_record_until_the_stage_record():
    declared = D.declared()
    got = {name: (declared[name].repo, D.locked(name)["revision"]) for name in STAGE_OF_RECORD}
    if not _STAGE_RECORD.is_file():
        assert got == STAGE_OF_RECORD
        assert {name: D.locked(name)["repo"] for name in STAGE_OF_RECORD} == {
            name: repo for name, (repo, _rev) in STAGE_OF_RECORD.items()
        }
        return
    record = json.loads(_STAGE_RECORD.read_text(encoding="utf-8"))
    want = {name: (record["datasets"][name]["repo"], record["datasets"][name]["revision"]) for name in STAGE_OF_RECORD}
    assert got == want
    assert not any(repo.endswith("-8d96d36") for repo, _rev in got.values())


def test_delete_check_reads_the_stage_of_record_from_a_given_lock(tmp_path, monkeypatch):
    """The delete check reads its pins from the lock and calibration pin it is given: on a lock
    fixture with the three ``-8d96d36`` entries, the pin set holds the three ids and names the fixture as their source,
    and no tree state enters it (the tree's lock and calibration pin are made unreadable)."""
    from scripts.hf_jobs import storage_budget as S

    lock = tmp_path / "fixture.lock.json"
    lock.write_text(
        json.dumps({name: {"repo": repo, "revision": rev} for name, (repo, rev) in STAGE_OF_RECORD.items()}),
        encoding="utf-8",
    )
    calib = tmp_path / "fixture_calibration.toml"
    calib.write_text('dataset = "karstenskyt/calib-fixture"\nrevision = "' + "c" * 40 + '"\n', encoding="utf-8")
    monkeypatch.setattr(S, "_LOCK", tmp_path / "absent.lock.json")
    monkeypatch.setattr(S, "_CALIBRATION", tmp_path / "absent_calibration.toml")
    pins = S.cycle_pins(lock=lock, calibration=calib)
    assert pins == {
        **{repo: f"{lock.name}:{name}" for name, (repo, _rev) in STAGE_OF_RECORD.items()},
        "karstenskyt/calib-fixture": f"{calib.name}@{'c' * 40}",
    }
    stops = S.delete_check([repo for repo, _rev in STAGE_OF_RECORD.values()], pins)
    assert len(stops) == 3 and all(f"pinned by {lock.name}:" in s for s in stops)
