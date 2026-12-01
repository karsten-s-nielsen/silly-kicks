"""The four new staged datasets (refit 4.144.0): `tracking_corpus`, `events_corpus`,
`sb360_corpus` and `raw_provider`, each staged on the DGX by its driver over the shared core (`scripts._stage_core`).

Fakes only: a fake source returns the loader's `LoadedMatch` for toy matches, so each staged unit is compared with
what the load gave (frames, actions, home team, report, visible area), and the raw-file stage copies a toy cache."""

from __future__ import annotations

import hashlib
import importlib
import json
import pathlib
import types
from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest

from scripts._driver_sources import LoadedMatch
from scripts._toy_corpora import _game_actions, _game_frames
from scripts._tracking_reports import report_from_row
from silly_kicks.tracking.schema import TrackingConversionReport
from tests.scripts._stage_harness import strings_as_object


def _same(staged: pd.DataFrame, loaded: pd.DataFrame) -> None:
    """A staged table equals its load; under pandas 3 either side may type a string column `str`."""
    pd.testing.assert_frame_equal(strings_as_object(staged), strings_as_object(loaded))


def _report(provider: str = "skillcorner") -> TrackingConversionReport:
    return TrackingConversionReport(
        provider=provider,
        total_input_frames=40,
        total_output_rows=920,
        n_periods=2,
        frame_coverage_per_period={1: 1.0, 2: 0.98},
        ball_out_seconds_per_period={1: 3.5, 2: 0.0},
        nan_rate_per_column={"x": 0.01},
        derived_speed_rows=12,
        unrecognized_player_ids={"p9", "p3"},
        n_teams_gk_derived=1,
    )


def _match(provider: str, game: str, *, events_only: bool = False) -> LoadedMatch:
    frames = None if events_only else _game_frames(game, provider, n_frames=10, seed=1)
    actions = _game_actions(game, n_frames=20, home=1, away=2)
    report = _report(provider) if (provider == "skillcorner" and not events_only) else None
    # The loader's shape: each polygon a (n_vertices, 2) float64 array (not nested lists, which parquet stores as is).
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    area = pd.DataFrame({"action_id": [0, 1], "polygon": [tri, tri[::-1].copy()]})
    return LoadedMatch(provider, game, actions, frames, "1", area if provider == "statsbomb" else None, report)


def _frames(m: LoadedMatch) -> pd.DataFrame:
    """The match's frames (a tracking load has them)."""
    assert m.frames is not None
    return m.frames


def _area(m: LoadedMatch) -> pd.DataFrame:
    """The match's visible-area table (an SB360 load has it)."""
    assert m.visible_area is not None
    return m.visible_area


def _source(matches: Mapping[tuple[str, str], LoadedMatch | Exception]):
    refs = [types.SimpleNamespace(key=k, provider=k[0], match_id=k[1]) for k in sorted(matches)]

    def load(ref):
        m = matches[ref.key]
        if isinstance(m, Exception):
            raise m
        return m

    return refs, load


def _roster(matches) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p, g in matches:
        out.setdefault(p, []).append(g)
    return out


# ---- tracking_corpus -------------------------------------------------------------------------------------


def test_tracking_corpus_equals_full_loads(tmp_path):
    from scripts import stage_tracking_corpus as T

    matches = {(p, g): _match(p, g) for p, g in (("gradientsports", "901"), ("idsse", "902"), ("skillcorner", "903"))}
    refs, load = _source(matches)
    res = T.stage(refs, load, out=tmp_path, roster=_roster(matches))
    T.assemble(tmp_path)
    homes = json.loads((tmp_path / "home_teams.json").read_text(encoding="utf-8"))
    for (p, g), m in matches.items():
        stem = f"{p}__{g}"
        _same(pd.read_parquet(res.shard_dir / f"{stem}.parquet"), _frames(m))
        _same(pd.read_parquet(tmp_path / "_actions" / f"{stem}.parquet"), m.actions)
        assert all(homes[str(gid)] == str(m.home_team_id) for gid in _frames(m)["game_id"].unique())


def test_tracking_corpus_home_records_carry_the_match_date_and_team_names(tmp_path):
    """Each unit's ``_home/<stem>.json`` gains the manifest's match date and its two team names (refit 4.144.0: the
    xG trainer's hold-out and the goalmouth validator's StatsBomb mapping read them); a unit the manifest does not
    describe keeps only its home team."""
    from scripts import stage_tracking_corpus as T
    from scripts._driver_sources import staged_match_meta

    matches = {(p, g): _match(p, g) for p, g in (("gradientsports", "901"), ("idsse", "902"))}
    refs, load = _source(matches)
    meta = {("gradientsports", "901"): {"date": "2022-12-03", "home": "Netherlands", "away": "United States"}}
    T.stage(refs, load, out=tmp_path, roster=_roster(matches), match_meta=meta)
    gs = json.loads((tmp_path / "_home" / "gradientsports__901.json").read_text(encoding="utf-8"))
    assert (gs["match_date"], gs["home_team_name"], gs["away_team_name"]) == (
        "2022-12-03",
        "Netherlands",
        "United States",
    )
    assert gs["home_team_id"] == "1"
    other = json.loads((tmp_path / "_home" / "idsse__902.json").read_text(encoding="utf-8"))
    assert "match_date" not in other
    assert staged_match_meta(tmp_path.parent, tmp_path.name, "gradientsports__901") == {
        "match_date": "2022-12-03",
        "home_team_name": "Netherlands",
        "away_team_name": "United States",
    }
    assert staged_match_meta(tmp_path.parent, tmp_path.name, "idsse__902") is None


def test_match_meta_of_the_manifest_keeps_date_and_team_names():
    from scripts import stage_tracking_corpus as T

    manifest = {"gradientsports": [{"id": "10502", "date": "2022-12-03", "home": "Netherlands", "away": "United States",
                                    "visibility": "private", "artifacts": {}}]}  # fmt: skip
    assert T.match_meta_from_manifests(manifest) == {
        ("gradientsports", "10502"): {
            "date": "2022-12-03",
            "home": "Netherlands",
            "away": "United States",
            "visibility": "private",
        }
    }


def test_tracking_corpus_home_records_carry_the_manifest_visibility(tmp_path):
    """The per-match licensing visibility (the pining manifest's ``visibility``) rides each unit's ``_home`` record;
    `datasets record` keeps it in the lock, where the launcher labels a run's corpus (ADR-038; ADR-123 Amendment B,
    owner ruling 74). A match the manifest gave none has no field (the label reads it as ``private``)."""
    from scripts import stage_tracking_corpus as T

    matches = {(p, g): _match(p, g) for p, g in (("idsse", "902"), ("gradientsports", "901"))}
    refs, load = _source(matches)
    meta = {("idsse", "902"): {"date": "2023-05-27", "home": "a", "away": "b", "visibility": "public"}}
    T.stage(refs, load, out=tmp_path, roster=_roster(matches), match_meta=meta)

    def home(stem: str) -> dict:
        return json.loads((tmp_path / "_home" / f"{stem}.json").read_text(encoding="utf-8"))

    assert home("idsse__902")["visibility"] == "public"
    assert "visibility" not in home("gradientsports__901")


def test_tracking_corpus_report_equals_the_full_load_report(tmp_path):
    from scripts import stage_tracking_corpus as T

    matches = {("skillcorner", "903"): _match("skillcorner", "903"), ("idsse", "902"): _match("idsse", "902")}
    refs, load = _source(matches)
    T.stage(refs, load, out=tmp_path, roster=_roster(matches))
    T.assemble(tmp_path)
    reports = pd.read_parquet(tmp_path / "reports.parquet")
    assert list(reports["stem"]) == ["skillcorner__903"]  # SkillCorner only
    assert report_from_row(reports.iloc[0]) == matches[("skillcorner", "903")].report  # field by field


def test_tracking_corpus_records_the_s1_exclusions(tmp_path):
    from scripts import stage_tracking_corpus as T
    from scripts._loader_pining import MatchExcluded

    rates = {"player_off_pitch_rate": 0.31, "ball_off_pitch_rate": 0.42}
    matches = {
        ("skillcorner", "903"): _match("skillcorner", "903"),
        ("skillcorner", "904"): MatchExcluded("S1 geometry gate", details=rates),
    }
    refs, load = _source(matches)
    res = T.stage(refs, load, out=tmp_path, roster=_roster(matches))
    marker = json.loads((res.shard_dir / "skillcorner__904.excluded.json").read_text(encoding="utf-8"))
    assert marker["details"] == rates
    assert not (res.shard_dir / "skillcorner__904.parquet").exists()


def test_assemble_gathers_the_exclusion_markers_into_one_table(tmp_path):
    """A job fetches the files a stage DECLARES, and a marker's name is not known without a listing: ``--assemble``
    gathers the generation's markers into ``exclusions.json`` (the S1 rates of each excluded match), one fixed
    dataset-level file beside ``reports.parquet``."""
    from scripts import stage_tracking_corpus as T
    from scripts._loader_pining import MatchExcluded

    rates = {"player_off_pitch_rate": 0.31, "ball_off_pitch_rate": 0.42}
    matches = {
        ("skillcorner", "903"): _match("skillcorner", "903"),
        ("skillcorner", "904"): MatchExcluded("S1 geometry gate", details=rates),
    }
    refs, load = _source(matches)
    T.stage(refs, load, out=tmp_path, roster=_roster(matches))
    summary = T.assemble(tmp_path)
    table = json.loads((tmp_path / "exclusions.json").read_text(encoding="utf-8"))
    assert table == {"skillcorner__904": {"reason": "S1 geometry gate", "details": rates}}
    assert summary["exclusions"] == 1 and summary["units"] == 1


def test_assemble_writes_an_empty_table_when_no_match_is_excluded(tmp_path):
    from scripts import stage_tracking_corpus as T

    matches = {("idsse", "902"): _match("idsse", "902")}
    refs, load = _source(matches)
    T.stage(refs, load, out=tmp_path, roster=_roster(matches))
    assert T.assemble(tmp_path)["exclusions"] == 0
    assert json.loads((tmp_path / "exclusions.json").read_text(encoding="utf-8")) == {}


# ---- events_corpus / sb360_corpus ------------------------------------------------------------------------------


def test_events_corpus_equals_events_only_loads(tmp_path):
    from scripts import stage_events_corpus as E

    matches = {(p, g): _match(p, g, events_only=True) for p, g in (("statsbomb", "905"), ("skillcorner", "903"))}
    refs, load = _source(matches)
    res = E.stage(refs, load, out=tmp_path, roster=_roster(matches))
    for (p, g), m in matches.items():
        _same(pd.read_parquet(res.shard_dir / f"{p}__{g}.parquet"), m.actions)


def test_sb360_corpus_equals_full_loads(tmp_path):
    from scripts import stage_sb360_corpus as B

    m = _match("statsbomb", "905")
    matches = {("statsbomb", "905"): m}
    refs, load = _source(matches)
    res = B.stage(refs, load, out=tmp_path, roster=_roster(matches))
    _same(pd.read_parquet(res.shard_dir / "statsbomb__905.parquet"), _frames(m))
    _same(pd.read_parquet(tmp_path / "_actions" / "statsbomb__905.parquet"), m.actions)
    area = pd.read_parquet(tmp_path / "_visible_area" / "statsbomb__905.parquet")
    assert area["action_id"].tolist() == _area(m)["action_id"].tolist()
    assert [np.asarray(p.tolist(), dtype=float).tolist() for p in area["polygon"]] == [
        p.tolist() for p in _area(m)["polygon"]
    ]


# ---- raw_provider ----------------------------------------------------------------------------------------


def _toy_cache(root: pathlib.Path) -> pathlib.Path:
    files = {
        "skillcorner/903": ["skillcorner_903_events.parquet", "skillcorner_903_tracking.parquet",
                            "skillcorner_903_metadata.json", "skillcorner_903_notes.txt"],
        "idsse/DFL-1": ["idsse_DFL-1_events.xml", "idsse_DFL-1_metadata.xml", "idsse_DFL-1_tracking.xml"],
        "gradientsports/10503": ["gradientsports_10503_events.json", "gradientsports_10503_metadata.json",
                                 "gradientsports_10503_roster.json", "gradientsports_10503_tracking.jsonl.bz2"],
    }  # fmt: skip
    for folder, names in files.items():
        (root / folder).mkdir(parents=True)
        for n in names:
            (root / folder / n).write_bytes(hashlib.sha256(n.encode()).digest() * 3)
    return root


def test_raw_provider_holds_only_the_listed_files(tmp_path):
    from scripts import stage_raw_provider as R

    cache = _toy_cache(tmp_path / "cache")
    roster = {"skillcorner": ["903"], "idsse": ["DFL-1"], "gradientsports": ["10503"]}
    out = tmp_path / "out"
    R.stage(cache, out=out, roster=roster)
    got = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.parts[-2] != "shards"
                 and "shards" not in p.relative_to(out).parts and not p.name.startswith("manifest"))  # fmt: skip
    want = sorted(
        f"{prov}/{m}/{f.name}"
        for prov, ids in roster.items()
        for m in ids
        for f in (cache / prov / m).iterdir()
        if R.listed(prov, f.name)
    )
    assert got == want
    assert "skillcorner/903/skillcorner_903_notes.txt" not in got  # not a file any raw reader reads
    # Owner ruling 2026-11-22: the G1 dump converts the idsse tracking too, so it is staged.
    assert "idsse/DFL-1/idsse_DFL-1_tracking.xml" in got
    for rel in got:
        assert (out / rel).read_bytes() == (cache / rel).read_bytes()  # byte-equal


def test_the_raw_file_rules_are_the_p2_union():
    """The data audit's kinds: SkillCorner events, tracking and metadata; idsse events, metadata and tracking XML (the
    tracking by the owner's ruling of 2026-11-22: the G1 dump converts it); GS all four."""
    from scripts import stage_raw_provider as R

    assert R.RAW_KINDS == {
        "skillcorner": ("events", "metadata", "tracking"),
        "idsse": ("events", "metadata", "tracking"),
        "gradientsports": ("events", "metadata", "roster", "tracking"),
    }


# ---- every stager: the dry run, the corpus each entry point keeps ----------------------------------------------


@pytest.mark.parametrize(
    "module", ["stage_tracking_corpus", "stage_events_corpus", "stage_sb360_corpus", "stage_raw_provider"]
)
def test_stage_dry_run_lists_counts_and_sizes_and_writes_nothing(tmp_path, module, capsys):
    mod = importlib.import_module(f"scripts.{module}")
    cache = _toy_cache(tmp_path / "cache")
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps({"skillcorner": ["903"], "idsse": ["DFL-1"]}), encoding="utf-8")
    out = tmp_path / "out"
    mod.main(["--cache-dir", str(cache), "--out", str(out), "--roster-json", str(roster), "--dry-run"])
    printed = capsys.readouterr().out
    assert "skillcorner: 1 matches" in printed and "idsse: 1 matches" in printed and "source bytes" in printed
    assert not out.exists() or not any(out.iterdir())


def test_each_dataset_keeps_the_entry_points_corpus():
    """For each entry point, its dataset's committed roster holds the current corpus the data audit gives for it
    (matches per provider)."""
    from scripts.hf_jobs.rosters import CURRENT_CORPUS, roster

    for (dataset, entry), need in CURRENT_CORPUS.items():
        have = roster(dataset)
        for provider, n in need.items():
            assert len(have.get(provider, ())) >= n, (
                f"{entry}: {dataset} holds {provider} {len(have.get(provider, ()))} < {n}"
            )
