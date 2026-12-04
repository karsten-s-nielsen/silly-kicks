"""The GK-observability research (``docs/research/gk-observability``) on the SkillCorner Open Data snapshot.

Refit 4.144.0 (owner ruling 27): `gk_observability_multi` and `outfield_detection_probe` are ADR-128
pipelines over the staged private snapshot of SkillCorner Open Data (A-League 2024/25, MIT), read through
`scripts._sc_open_data`; one unit per match, the report renders what each main printed and wrote."""

from __future__ import annotations

import importlib

import pytest

from scripts import _sc_open_data as S
from scripts._toy_corpora import SC_OPEN_TOY_MATCHES, build_sc_open_data

GKO = "docs.research.gk-observability.gk_observability_multi"
OFP = "docs.research.gk-observability.outfield_detection_probe"


def test_the_snapshot_listing_is_the_units_in_its_order(tmp_path):
    build_sc_open_data(tmp_path)
    refs = S.snapshot_refs(tmp_path)
    assert [(r.match_id, r.index) for r in refs] == [(m, i) for i, m in enumerate(SC_OPEN_TOY_MATCHES)]
    mid = refs[0].match_id
    assert refs[0].key == ("skillcorner", str(mid))
    assert refs[0].files == (
        f"matches/{mid}/{mid}_match.json",
        f"matches/{mid}/{mid}_dynamic_events.csv",
        f"matches/{mid}/{mid}_tracking_extrapolated.jsonl",
    )


def test_a_snapshot_match_loads_its_three_files(tmp_path):
    build_sc_open_data(tmp_path)
    meta, ev, t = S.load_snapshot_match(tmp_path, S.snapshot_refs(tmp_path)[0])
    assert meta["pitch_length"] == 105 and "event_type" in ev.columns
    assert t.column_names == list(S.TRK_COLS) and t.num_rows == 700


def test_a_gzipped_tracking_file_is_refused(tmp_path):
    import gzip

    build_sc_open_data(tmp_path)
    ref = S.snapshot_refs(tmp_path)[0]
    trk = tmp_path / ref.files[2]
    trk.write_bytes(gzip.compress(trk.read_bytes()))
    with pytest.raises(RuntimeError, match="gzipped tracking"):
        S.load_snapshot_match(tmp_path, ref)


def _run(module, tmp_path):
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    pipe = importlib.import_module(module).PIPELINE
    data = build_toy_for(pipe.module, tmp_path / "data")
    ctx = run_in_process(pipe, list(TOY_PARAMS[pipe.module]), store=tmp_path / "s", data_root=data)
    return export(ctx, tmp_path / "out")


def test_the_gk_observability_pipeline_writes_its_tables(tmp_path):
    out = _run(GKO, tmp_path)
    assert sorted(f.name for f in out.iterdir()) == [
        "gk_observability_public.csv",
        "gk_observability_public_curve.csv",
        "gk_observability_public_pergk.csv",
        "report.txt",
    ]
    text = (out / "report.txt").read_text(encoding="utf-8")
    first, second = SC_OPEN_TOY_MATCHES
    assert text.startswith(f"tier=public  matches={len(SC_OPEN_TOY_MATCHES)}\n[taxonomy from {first}]")
    assert f"[ok {first}]" in text and f"[ok {second}]" in text and text.count("[taxonomy from") == 1
    assert "00 baseline (all live frames)" in (out / "gk_observability_public.csv").read_text(encoding="utf-8")


def test_a_failed_match_is_reported_and_the_rest_counted(tmp_path):
    mod = importlib.import_module(GKO)
    build_sc_open_data(tmp_path)
    ref = S.snapshot_refs(tmp_path)[0]
    (tmp_path / ref.files[2]).unlink()
    unit = mod.match_contributions(tmp_path, ref)
    assert unit["error"].startswith("FileNotFoundError") and unit["acc"] == {}


def test_the_outfield_probe_pipeline_writes_its_table(tmp_path):
    out = _run(OFP, tmp_path)
    assert sorted(f.name for f in out.iterdir()) == ["outfield_detection_public.csv", "report.txt"]
    text = (out / "report.txt").read_text(encoding="utf-8")
    n = len(SC_OPEN_TOY_MATCHES)
    assert text.startswith(f"PUBLIC SkillCorner matches: {n}\n")
    assert all(f"[ok {m}] ({i + 1}/{n})" in text for i, m in enumerate(SC_OPEN_TOY_MATCHES))
    assert "outfield per-player-frame detection rate" in text
