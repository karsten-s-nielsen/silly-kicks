"""Corpus widening spec 6.1 / 6.2 (ADR-132): every dataset declares `raw` + `provenance`; `datasets record` checks
the provenance against the registries and records `public_ids` for the public-arm units; every repo this repo
STAGES is a private Hub repo (record and the campaign mount preflight refuse otherwise, fail-closed)."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import pytest

from scripts._driver_sources import stems_sha256
from scripts.hf_jobs import arm_policy
from scripts.hf_jobs import campaign as C
from scripts.hf_jobs import datasets as D
from scripts.hf_jobs import preflight as P

_HEAD = """[datasets.{name}]
repo = "silly-kicks/{repo}"
kind = "flat_tc3"
access = "mount"
read_concurrency = 4
"""


def _toml(tmp_path, body: str) -> pathlib.Path:
    p = tmp_path / "datasets.toml"
    p.write_text(body, encoding="utf-8")
    return p


def _fixture(tmp_path, monkeypatch, entries: dict[str, tuple[str, str, list[str]]]):
    """Fixture datasets ``name -> (raw, provenance, stems)``; staged flat shards; providers from the stem."""
    body = ""
    stems_of = {}
    for name, (raw, prov, stems) in entries.items():
        body += _HEAD.format(name=name, repo=f"fx-{name}") + f'raw = "{raw}"\nprovenance = "{prov}"\n\n'
        stems_of[f"silly-kicks/fx-{name}"] = stems
    monkeypatch.setattr(D, "DECLARED", _toml(tmp_path, body))
    conv = {"idsse": "sportec"}
    monkeypatch.setattr(
        D,
        "_source_provider",
        lambda fs, path: conv.get(path.split("/")[-1].split("__")[0], path.split("/")[-1].split("__")[0]),
    )
    monkeypatch.setattr(D, "measure_id_kinds", lambda *a, **k: {})
    return stems_of


class _Api:
    def __init__(self, stems_of, private: Any = True, fail=False):
        self.stems_of, self.private, self.fail = stems_of, private, fail

    def dataset_info(self, repo, revision=None, **kw):
        if self.fail:
            raise ConnectionError("network down")
        private = self.private(repo) if callable(self.private) else self.private
        return type("I", (), {"sha": "f" * 40, "private": private})()

    def list_repo_files(self, repo, repo_type=None, revision=None):
        return ["home_teams.json"] + [f"shards/g/{s}.parquet" for s in self.stems_of.get(repo, [])]


_OBTAINABLE = ["skillcorner__1874553", "idsse__DFL-MAT-J03WMX", "gradientsports__3812"]
_PROBE = ["gradientsports__10502"]
_LICENSED = ["skillcorner__1021404"]


def test_fields_required(tmp_path, monkeypatch):
    base = _HEAD.format(name="a", repo="fx-a")
    for body in (base + 'raw = "restricted"\n', base + 'provenance = "public"\n'):
        monkeypatch.setattr(D, "DECLARED", _toml(tmp_path, body))
        with pytest.raises(ValueError, match=r"raw.*provenance|provenance.*raw"):
            D.declared()
    monkeypatch.setattr(
        D, "DECLARED", _toml(tmp_path, base + 'raw = "restricted"\nprovenance = "public"\nvisibility = "public"\n')
    )
    with pytest.raises(ValueError, match="visibility"):
        D.declared()
    monkeypatch.setattr(D, "DECLARED", _toml(tmp_path, base + 'raw = "open"\nprovenance = "public"\n'))
    with pytest.raises(ValueError, match="raw"):
        D.declared()


def test_committed_declarations_carry_the_spec_values():
    want = {
        "tracking": ("restricted", "extended"),
        "tc3": ("restricted", "extended"),
        "xshot17": ("redistributable", "public"),
        "xshot115": ("restricted", "extended"),
        "xcross_probe": ("restricted", "public"),
        "sb360": ("restricted", "extended"),
        "corners": ("restricted", "extended"),
        "sb_open": ("redistributable", "public"),
        "coordination": ("restricted", "extended"),
    }
    got = {n: (d.raw, d.provenance) for n, d in D.declared().items()}
    assert got == want


def test_receiver_mapping():
    import scripts.hf_jobs.campaign as C

    insts = C.instances(C.load_campaign(pathlib.Path("scripts/hf_jobs/campaigns/refit.toml")), "0" * 40)
    recv = next(i for i in insts if i.job == "receiver_model")
    args = list(recv.args)
    assert args[args.index("--corpus-visibility") + 1] == "restricted"  # sb360
    from scripts.train_receiver_model import corpus_visibility_arg  # the receiver's adapter owns it (cycle 3a)

    assert corpus_visibility_arg(D.declared()["sb360"]) == "restricted"
    assert corpus_visibility_arg(D.declared()["sb_open"]) == "public"


def test_provenance_checked_at_record(tmp_path, monkeypatch):
    stems_of = _fixture(
        tmp_path,
        monkeypatch,
        {
            "ok": ("restricted", "public", _OBTAINABLE + _PROBE),
            "bad": ("restricted", "public", _OBTAINABLE + _LICENSED),
            "ext": ("restricted", "extended", _OBTAINABLE + _LICENSED),
            "under": ("restricted", "extended", _OBTAINABLE),
        },
    )
    api = _Api(stems_of)
    lock = tmp_path / "lock.json"
    D.record("ok", policy=arm_policy, api=api, fs=object(), lock_path=lock)
    D.record("ext", policy=arm_policy, api=api, fs=object(), lock_path=lock)
    with pytest.raises(ValueError, match="provenance"):
        D.record("bad", policy=arm_policy, api=api, fs=object(), lock_path=lock)
    with pytest.raises(ValueError, match="provenance"):
        D.record("under", policy=arm_policy, api=api, fs=object(), lock_path=lock)
    assert set(json.loads(lock.read_text(encoding="utf-8"))) == {"ok", "ext"}


def test_public_ids_recorded_for_public_arm_units(tmp_path, monkeypatch):
    stems_of = _fixture(tmp_path, monkeypatch, {"ext": ("restricted", "extended", _OBTAINABLE + _PROBE + _LICENSED)})
    committed = D.LOCK.read_bytes()
    entry = D.record("ext", policy=arm_policy, api=_Api(stems_of), fs=object(), lock_path=tmp_path / "lock.json")
    assert entry["public_ids"] == sorted(
        [["gradientsports", "3812"], ["idsse", "DFL-MAT-J03WMX"], ["skillcorner", "1874553"]]
    )
    assert D.LOCK.read_bytes() == committed  # the committed lock is not re-recorded


def test_public_ids_absent_without_public_arm_units(tmp_path, monkeypatch):
    stems_of = _fixture(tmp_path, monkeypatch, {"probe": ("restricted", "public", _PROBE)})
    entry = D.record("probe", policy=arm_policy, api=_Api(stems_of), fs=object(), lock_path=tmp_path / "lock.json")
    assert entry["public_ids"] is None


def test_private_repo_required(tmp_path, monkeypatch):
    stems_of = _fixture(tmp_path, monkeypatch, {"ok": ("restricted", "public", _OBTAINABLE)})
    with pytest.raises(ValueError, match="not a private"):
        D.record(
            "ok", policy=arm_policy, api=_Api(stems_of, private=False), fs=object(), lock_path=tmp_path / "lock.json"
        )
    with pytest.raises(ValueError, match="not a private"):
        D.require_private("silly-kicks/x", api=_Api({}, private=None))  # unknown visibility is not private
    D.require_private("silly-kicks/x", api=_Api({}, private=True))


def test_staged_repos_exempt_only_the_upstream_open_source():
    sb_open = D.declared()["sb_open"]
    assert D.staged_repos(sb_open) == ["karstenskyt/hf-refit-sb-open"]  # the upstream statsbomb/open-data is exempt
    assert D.staged_repos(D.declared()["tc3"]) == ["karstenskyt/hf-refit-tracking"]


def test_the_private_data_of_every_run_is_in_the_1_tb_space():
    """The owner's rule of 2026-11-24: the buckets and the staged data sets, never in the org with its 100 GB."""
    stores = {r for d in D.declared().values() for r in D.staged_repos(d)}
    buckets = [C.load_campaign(p).bucket for p in sorted(pathlib.Path("scripts/hf_jobs/campaigns").glob("*.toml"))]
    assert stores == {"karstenskyt/hf-refit-tracking", "karstenskyt/hf-refit-sb-open"}
    assert {b.split("/")[0] for b in buckets} == {"karstenskyt"}


def test_private_check_fails_closed_on_api_error():
    with pytest.raises(ValueError, match="network down"):
        D.require_private("silly-kicks/x", api=_Api({}, fail=True))


def test_campaign_preflight_refuses_public_staged_repo():
    class _PubApi(_Api):
        def list_repo_files(self, repo, repo_type=None, revision=None):
            raise AssertionError("the private check runs first")

    c = P.check_datasets(
        ["xshot17", "sb_open"], api=_PubApi({}, private=lambda repo: repo != "karstenskyt/hf-refit-tracking")
    )
    assert not c.ok and c.detail.startswith("tracking: ") and "not a private" in c.detail
    report = P.assemble_report("fx", "0" * 40, "h", [c])
    assert not report["ok"]


def test_statsbomb_datasets_keep_their_declared_provenance():
    # sb360 is kind flat_tc3 but outside the tracking registries: no provenance check, no public_ids (spec 6.2).
    # The unit shape is the locked one (source_provider "snapshot": the SB360 freeze-frame shards).
    units = [{"stem": "statsbomb__3986784", "game": "3986784", "source_provider": "snapshot"}]
    arm_policy.check_provenance("sb360", D.declared()["sb360"], units)
    assert arm_policy.public_ids(units) is None


def test_a_mixed_dataset_classifies_by_its_tracking_units():
    # ADR-132 point 7, the mixed class (`corners`: tracking units and StatsBomb snapshot units). A snapshot unit is
    # not publicly obtainable here: it makes the provenance `extended` and enters no public arm.
    tracking = [{"stem": "idsse__DFL-MAT-J03WMX", "game": "DFL-MAT-J03WMX", "source_provider": "sportec"}]
    mixed = [*tracking, {"stem": "statsbomb__3986784", "game": "3986784", "source_provider": "snapshot"}]
    public = dataclasses.replace(D.declared()["corners"], provenance="public")
    arm_policy.check_provenance("t", public, tracking)  # non-vacuity: the tracking unit alone is public
    arm_policy.check_provenance("corners", D.declared()["corners"], mixed)
    with pytest.raises(ValueError, match="'extended'"):
        arm_policy.check_provenance("corners", public, mixed)
    assert arm_policy.public_ids(mixed) == arm_policy.public_ids(tracking) == [["idsse", "DFL-MAT-J03WMX"]]


def test_an_unregistered_provider_refuses_the_provenance_check():
    # Review B CW-IB-03 (spec 3, fail-closed): a provider that is neither in the tracking registries nor a known
    # non-tracking source cannot be classified, so `datasets record` refuses it instead of keeping its declared value.
    units = [{"stem": "metrica__1", "game": "1", "source_provider": "metrica"}]
    with pytest.raises(ValueError, match="cannot classify"):
        arm_policy.check_provenance("mx", D.declared()["sb360"], units)
    with pytest.raises(ValueError, match="cannot classify"):
        arm_policy.public_ids(units)


def test_every_locked_dataset_still_classifies():
    # Anti-rot for the refusal above: the real staged units of every locked dataset classify without error.
    staged = {name: D.locked(name)["units"] for name, d in D.declared().items() if d.kind == "flat_tc3"}
    assert set(staged) == {
        "tracking",
        "coordination",
        "corners",
        "sb360",
        "tc3",
        "xcross_probe",
        "xshot115",
        "xshot17",
    }
    for name, units in staged.items():
        arm_policy.check_provenance(name, D.declared()[name], units)
        arm_policy.public_ids(units)


def test_the_record_cli_injects_the_launcher_policy(monkeypatch, capsys):
    # datasets.py is in the in-job import closure and names no taxonomy symbol; `datasets record` routes through
    # the hf_jobs entry point, which injects arm_policy (ADR-123 Amendment B / ADR-132).
    from scripts.hf_jobs import __main__ as entry

    seen = {}

    def fake_record(name, *, policy, **kw):
        seen.update(name=name, policy=policy)
        return {"repo": "r", "units": []}

    monkeypatch.setattr(D, "record", fake_record)
    monkeypatch.setattr("scripts.hf_jobs.hub_client.install_timeouts", lambda: None)
    assert entry.main(["datasets", "record", "xshot17"]) == 0
    assert seen == {"name": "xshot17", "policy": arm_policy}
    assert '"repo": "r"' in capsys.readouterr().out
    with pytest.raises(TypeError):
        D.record("xshot17")  # pyright: ignore[reportCallIssue]  -- no default policy: a caller must inject it


# ---- a selection: a list of matches of a store ------------------------------------------------------------


_SELECTION = '[datasets.{}]\nof = "{}"\nraw = "restricted"\nprovenance = "{}"\n\n'
_ALL = _OBTAINABLE + _PROBE + _LICENSED


class _Store:
    """The data set `store` with five matches, `flat` with the matches of `part`, and two selections of `store`:
    `part` (public) and `most` (with the licensed match)."""

    def __init__(self, tmp_path, monkeypatch):
        flat = ("restricted", "public", _OBTAINABLE)
        self.stems_of = _fixture(tmp_path, monkeypatch, {"store": ("restricted", "extended", _ALL), "flat": flat})
        self.toml, self.path = tmp_path / "datasets.toml", tmp_path / "lock.json"
        self.declare(_SELECTION.format("part", "store", "public") + _SELECTION.format("most", "store", "extended"))
        monkeypatch.setattr(D, "LOCK", self.path)
        monkeypatch.setattr(
            D, "measure_id_kinds", lambda name, rec, **k: {u["stem"].split("__")[0]: "str" for u in rec["units"]}
        )
        self.record("store")
        self.select("part", _OBTAINABLE)
        self.select("most", _OBTAINABLE + _LICENSED)

    def declare(self, more: str) -> None:
        self.toml.write_text(self.toml.read_text(encoding="utf-8") + more, encoding="utf-8")

    def record(self, name, stems=None):
        if stems is not None:
            self.stems_of["silly-kicks/fx-store"] = stems
        return D.record(name, policy=arm_policy, api=_Api(self.stems_of), fs=object(), lock_path=self.path)

    def select(self, name, stems, now=None):
        ids: dict[str, list[str]] = {}
        for provider, match in (s.split("__") for s in stems):
            ids.setdefault(provider, []).append(match)
        return D.record_selection(name, ids, policy=arm_policy, lock_path=self.path, now=now)

    def lock(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def edit(self, name, **fields) -> None:
        """A change of the lock by hand."""
        lock = self.lock()
        lock[name] |= fields
        self.path.write_text(json.dumps(lock), encoding="utf-8")


@pytest.fixture
def store(tmp_path, monkeypatch):
    return _Store(tmp_path, monkeypatch)


@pytest.mark.parametrize("key", ["repo", "kind", "access", "read_concurrency", "home_teams"])
def test_a_selection_with_a_field_of_the_store_is_refused(store, key):
    store.declare(_SELECTION.format("x", "store", "public").rstrip() + f"\n{key} = 4\n")
    with pytest.raises(ValueError, match=rf"x: .*\['{key}'\]"):
        D.declared()


@pytest.mark.parametrize("of", ["nowhere", "part"])
def test_a_selection_of_an_unknown_store_or_of_a_selection_is_refused(store, of):
    store.declare(_SELECTION.format("x", of, "public"))
    with pytest.raises(ValueError, match=f"x: '{of}' is no store"):
        D.declared()


def test_a_store_with_the_access_download_is_refused(store):
    store.declare(
        '[datasets.fetched]\nrepo = "o/r"\nkind = "flat_tc3"\nraw = "restricted"\nprovenance = "public"\n'
        'access = "download"\n\n'
    )
    assert D.declared()["fetched"].access == "download"  # no selection names it
    store.declare(_SELECTION.format("x", "fetched", "public"))
    with pytest.raises(ValueError, match="x: 'fetched' is no store"):
        D.declared()


def test_a_selection_takes_the_repository_and_the_kind_of_its_store(store):
    d = D.declared()
    part, whole = d["part"], d["store"]
    assert (part.of, part.store, whole.of, whole.store) == ("store", "store", None, "store")
    own = {"name": "part", "of": "store", "provenance": "public"}
    assert part == dataclasses.replace(whole, **own) and whole.provenance == "extended"
    assert D.staged_repos(part) == ["silly-kicks/fx-store"]


def test_a_selection_declares_its_own_raw_and_provenance(store):
    store.declare('[datasets.x]\nof = "store"\nraw = "restricted"\n')
    with pytest.raises(ValueError, match="x: every dataset declares both"):
        D.declared()


def test_the_composed_record_is_the_record_of_a_flat_data_set_with_these_matches(store):
    flat, composed, whole = store.record("flat"), D.locked("part", path=store.path), D.locked("store", path=store.path)
    assert set(flat) <= set(composed)
    same = ("units", "n_units", "identity", "public_ids", "kind", "home_teams", "generation", "provider_id_kinds")
    assert {k: composed[k] for k in same} == {k: flat[k] for k in same}
    assert (composed["repo"], composed["revision"]) == (whole["repo"], whole["revision"])
    assert composed["stems_sha256"] == stems_sha256(_OBTAINABLE) and whole["n_units"] == 5


def test_a_selection_has_the_id_kinds_of_its_own_providers(store):
    store.select("part", ["idsse__DFL-MAT-J03WMX"])
    assert D.locked("part", path=store.path)["provider_id_kinds"] == {"idsse": "str"}


def test_a_match_that_the_store_does_not_hold_is_refused_at_the_read(store):
    stems = sorted([*_OBTAINABLE, "idsse__other"])
    store.edit("part", stems=stems, n_units=4, stems_sha256=stems_sha256(stems))
    with pytest.raises(ValueError, match=r"part: .*'store'.*idsse__other"):
        D.locked("part", path=store.path)


def test_a_match_that_the_store_does_not_hold_is_refused_at_the_write(store):
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match=r"part: .*'store'.*idsse__other"):
        store.select("part", [*_OBTAINABLE, "idsse__other"])
    assert store.path.read_bytes() == before


@pytest.mark.parametrize("field, value", [("n_units", 2), ("stems_sha256", "0" * 64)])
def test_an_entry_whose_number_or_hash_is_not_that_of_its_list_is_refused(store, field, value):
    store.edit("part", **{field: value})
    with pytest.raises(ValueError, match=r"part: .*not that of its list"):
        D.locked("part", path=store.path)


def test_recording_the_store_keeps_every_list(store):
    before = store.lock()
    store.edit("part", identity={}, public_ids=None)  # the entry is made again, and its list is not
    assert store.record("store", [*_ALL, "idsse__DFL-MAT-J03WOH"])["n_units"] == 6
    after = store.lock()
    for name in ("part", "most"):
        assert {**after[name], "recorded_at": None} == {**before[name], "recorded_at": None}


def test_recording_the_store_without_a_match_of_a_selection_is_refused(store):
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match=r"most: .*'store'.*skillcorner__1021404"):
        store.record("store", _OBTAINABLE + _PROBE + ["skillcorner__1886347", "skillcorner__9"])
    assert store.path.read_bytes() == before


def test_recording_a_selection_changes_that_entry_alone(store):
    before = store.lock()
    entry = store.select("most", [*_LICENSED, "idsse__DFL-MAT-J03WMX"], now="2026-01-01T00:00:00+00:00")
    after = store.lock()
    assert {n for n in after if after[n] != before[n]} == {"most"} and after["most"] == entry
    assert entry["of"] == "store" and entry["recorded_at"] == "2026-01-01T00:00:00+00:00"
    assert entry["stems"] == ["idsse__DFL-MAT-J03WMX", "skillcorner__1021404"] and entry["n_units"] == 2
    assert entry["public_ids"] == [["idsse", "DFL-MAT-J03WMX"]]


def test_a_selection_is_not_recorded_without_a_file_nor_a_store_with_one(store):
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match=r"part: .*--match-ids-json"):
        store.record("part")
    with pytest.raises(ValueError, match=r"store: .*no list"):
        store.select("store", _ALL)
    assert store.path.read_bytes() == before


def test_each_selection_is_checked_against_its_own_provenance(store):
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match="part: declared provenance = 'public'"):
        store.select("part", _OBTAINABLE + _LICENSED)
    store.toml.write_text(
        store.toml.read_text(encoding="utf-8").replace(
            _SELECTION.format("most", "store", "extended"), _SELECTION.format("most", "store", "public")
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="most: declared provenance = 'public'"):
        store.record("store")
    assert store.path.read_bytes() == before


def test_id_kinds_refuses_a_selection_and_the_lock_keeps_its_bytes(store):
    before = store.path.read_bytes()
    with pytest.raises(ValueError, match=r"part: .*'store'"):
        D.main(["id-kinds", "part"])
    assert store.path.read_bytes() == before
    assert D.main(["id-kinds", "store"]) == 0


def test_the_record_cli_reads_the_list_of_a_selection_from_a_file(tmp_path, monkeypatch, capsys):
    from scripts.hf_jobs import __main__ as entry

    file, seen = tmp_path / "ids.json", {}
    file.write_text('{"idsse": ["DFL-MAT-J03WMX"]}', encoding="utf-8")

    def fake(name, match_ids, *, policy):
        seen.update(name=name, match_ids=match_ids, policy=policy)
        return {"of": "store", "n_units": 1, "stems": ["idsse__DFL-MAT-J03WMX"]}

    monkeypatch.setattr(D, "record_selection", fake)
    monkeypatch.setattr("scripts.hf_jobs.hub_client.install_timeouts", lambda: None)
    assert entry.main(["datasets", "record", "part", "--match-ids-json", str(file)]) == 0
    assert seen == {"name": "part", "match_ids": {"idsse": ["DFL-MAT-J03WMX"]}, "policy": arm_policy}
    assert json.loads(capsys.readouterr().out) == {"of": "store", "n_units": 1}
