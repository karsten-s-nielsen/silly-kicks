"""The fixture extractor sources its fixtures from the approved path (refit spec 5.8b): no warehouse path is left
in it, and each fixture it makes equals the committed file, or each difference has a named cause.

The idsse case reads the raw DFL files of match J03WMX (the pining cache's copies of the public files):
``SILLY_KICKS_IDSSE_RAW_DIR`` names their folder (on the DGX: ``~/pining_cache/idsse/DFL-MAT-J03WMX``); without it the
case is skipped with that reason.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pandas as pd
import pytest

from scripts import extract_provider_fixtures as E
from tests._idsse_fixtures import idsse_fixture_path

_SCRIPT = Path("scripts/extract_provider_fixtures.py")
_IDSSE_RAW = os.environ.get("SILLY_KICKS_IDSSE_RAW_DIR")

#: The committed idsse sample against the approved-path build, each difference with its cause. The committed file
#: was drawn from the lakehouse bronze by the removed warehouse query; the build draws from this library's parser.
IDSSE_SAMPLE_DIFFERENCES = {
    "rows": "the committed 300 non-keeper rows are a Spark `ORDER BY rand(42)` draw; the build draws with "
    "numpy.random.default_rng(42) (the 8 keeper Play rows are in both)",
    "only_committed_columns": "`_ingested_at` is the lakehouse ingestion timestamp, not a DFL attribute",
    "match_id": "the lakehouse bronze kept the pre-close-out `idsse_` prefix; the parser writes the bare DFL id",
    "dtypes": "the lakehouse Arrow-to-pandas read gave object columns with None; the parser's finalize_bronze_df "
    "gives the nullable string dtype with <NA>",
    "period": "the lakehouse bronze put 6 first-half rows in period 2 (with negative period times); the parser "
    "derives the period from the kickoff scan",
    "timestamp_seconds": "the same 6 rows: their time follows the period (see `period`)",
}


def _norm(series: pd.Series) -> pd.Series:
    return series.astype(object).map(lambda v: "<missing>" if pd.isna(v) else str(v))


def _differences(built: pd.DataFrame, committed: pd.DataFrame) -> set[str]:
    """The kinds of difference between a build and the committed file: rows, columns, dtypes, and every column whose
    values differ on the shared rows (missing values compared as missing, whatever their representation)."""
    out: set[str] = set()
    key_b, key_c = built["event_id"].astype(str), committed["event_id"].astype(str)
    if set(key_b) != set(key_c):
        out.add("rows")
    if set(committed.columns) - set(built.columns):
        out.add("only_committed_columns")
    if set(built.columns) - set(committed.columns):
        out.add("only_built_columns")
    common = [c for c in committed.columns if c in built.columns]
    if any(str(built[c].dtype) != str(committed[c].dtype) for c in common):
        out.add("dtypes")
    shared = sorted(set(key_b) & set(key_c))
    b = built.set_index(key_b).loc[shared]
    c = committed.set_index(key_c).loc[shared]
    out |= {col for col in common if not _norm(b[col]).equals(_norm(c[col]))}
    return out


def test_no_databricks_reference():
    text = _SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(text)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "databricks" not in imported
    assert "databricks" not in text.lower()
    assert not re.search(r"DATABRICKS_|dbsql|sql\.connect", text)


@pytest.mark.parametrize("provider", ["metrica", "idsse"])
def test_committed_fixtures_regenerate_equal(provider, tmp_path):
    if provider == "metrica":
        import pyarrow as pa
        import pyarrow.parquet as pq

        def _logical(path: Path) -> list[tuple[str, object]]:  # a pandas 3 `str` column writes `large_string`
            return [(f.name, pa.string() if pa.types.is_large_string(f.type) else f.type) for f in pq.read_schema(path)]

        E._extract_metrica(tmp_path / "sample_match.parquet")
        built, committed = tmp_path / "sample_match.parquet", Path("tests/datasets/metrica/sample_match.parquet")
        # The content and the column types, not the bytes: the footer names its writer (`created_by`, the pyarrow
        # version) and the string width follows the writing pandas, so equal bytes hold only under the versions that
        # wrote the committed file.
        assert _logical(built) == _logical(committed)
        pd.testing.assert_frame_equal(pd.read_parquet(built), pd.read_parquet(committed), check_exact=True)
        return
    if not _IDSSE_RAW:
        pytest.skip("SILLY_KICKS_IDSSE_RAW_DIR (the raw DFL files of J03WMX) is not set")
    raw = Path(_IDSSE_RAW)
    built = E.build_idsse_sample(raw / "idsse_DFL-MAT-J03WMX_metadata.xml", raw / "idsse_DFL-MAT-J03WMX_events.xml")
    committed = pd.read_parquet(idsse_fixture_path("sample_match"))
    assert _differences(built, committed) == set(IDSSE_SAMPLE_DIFFERENCES)
    assert len(built) == len(committed) == 308  # the same shape: 8 keeper rows and 300 drawn


def test_the_idsse_sample_draw_is_deterministic_and_keeps_every_keeper_row(monkeypatch):
    rows = 30
    bronze = pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(rows)],
            "event_type": ["Play"] * rows,
            "play_goal_keeper_action": ["throwOut" if i % 7 == 0 else None for i in range(rows)],
            "period": [1 + i // 15 for i in range(rows)],
            "timestamp_seconds": [float(rows - i) for i in range(rows)],
        }
    )
    import scripts.build_idsse_per_period_fixture as B

    monkeypatch.setattr(B, "build", lambda match_info, events: bronze)
    monkeypatch.setattr(E, "_IDSSE_N_OTHER_ROWS", 10)
    first = E.build_idsse_sample(Path("info"), Path("events"))
    assert first.equals(E.build_idsse_sample(Path("info"), Path("events")))
    assert first["play_goal_keeper_action"].notna().sum() == 5 and len(first) == 15
    assert first[["period", "timestamp_seconds"]].equals(
        first[["period", "timestamp_seconds"]].sort_values(["period", "timestamp_seconds"]).reset_index(drop=True)
    )


def test_the_per_period_variants_are_refused_before_any_work(monkeypatch):
    import sys

    monkeypatch.setattr(E, "_extract_metrica", lambda *a, **k: pytest.fail("no work before the refusal"))
    monkeypatch.setattr(
        sys, "argv", ["extract_provider_fixtures.py", "--provider", "metrica", "--variant", "per_period"]
    )
    with pytest.raises(SystemExit) as exc:
        E.main()
    assert exc.value.code == 2
