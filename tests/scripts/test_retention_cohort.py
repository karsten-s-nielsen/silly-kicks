"""The retention (rho) cohort from tracking frames, not the lakehouse (refit 4.144.0; spec
docs/superpowers/specs/2026-11-23-gk-distribution-geometry-design.md sections 3 and 5)."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd

from scripts._retention_cohort import build_retention_cohort
from tests.scripts._stage_harness import strings_as_object
from tests.xtgk._gk_geometry_fixture import trusted_match

#: The contract: the columns `_loader_databricks.load_retention_cohort` returned (its `_RETENTION_SQL` select, the
#: SPADL ids it mapped, and the stamp of `apply_resolved_gk_geometry`), each with its dtype. ``None``: the provider's
#: own id dtype, kept as the converter wrote it (ADR-019).
RETENTION_COLUMNS = {
    "game_id": None,
    "period_id": "int64",
    "action_id": "int64",
    "time_seconds": "float64",
    "team_id": None,
    "player_id": None,
    "start_x": "float64",
    "start_y": "float64",
    "end_x": "float64",
    "end_y": "float64",
    "action_type": "object",
    "action_result": "object",
    "possession_id": "int64",
    "data_source": "object",
    "pressure": "float64",
    "is_gk_distribution": "bool",
    "xt_gk_origin_x": "float64",
    "xt_gk_origin_y": "float64",
    "xt_gk_dest_x": "float64",
    "xt_gk_dest_y": "float64",
    "xt_gk_origin_source": "object",
    "xt_gk_dest_source": "object",
    "type_id": "int64",
    "result_id": "int64",
    "gk_geometry_source": "object",
}


def _cohort():
    actions, frames = trusted_match()
    return actions, frames, build_retention_cohort(actions, frames, provider="gradientsports")


def test_cohort_has_the_columns_and_dtypes_of_the_retention_sql():
    actions, _frames, cohort = _cohort()
    # `time_source` rides along: `retains` reads it (an order_only anchor opens no window, ADR-135)
    assert set(cohort.columns) == set(RETENTION_COLUMNS) | {"time_source"}
    as_object = strings_as_object(cohort), strings_as_object(actions)  # pandas 3 `str` is the `object` string column
    for col, dtype in RETENTION_COLUMNS.items():
        assert str(as_object[0][col].dtype) == (dtype or str(as_object[1][col].dtype)), col
    assert set(cohort["data_source"]) == {"gradientsports"}
    sort = ["game_id", "period_id", "time_seconds", "action_id"]
    assert cohort.equals(cohort.sort_values(sort, kind="stable").reset_index(drop=True))


def test_cohort_columns_equal_the_library_functions():
    import silly_kicks.spadl.config as spadlconfig
    from silly_kicks.spadl import add_possessions
    from silly_kicks.tracking import add_pressure_on_actor
    from silly_kicks.xtgk import apply_resolved_gk_geometry, resolve_gk_distribution_geometry

    actions, frames, cohort = _cohort()
    by_id = cohort.set_index("action_id")
    want = actions.copy()
    want["possession_id"] = add_possessions(actions)["possession_id"].to_numpy()
    want["pressure"] = add_pressure_on_actor(actions, frames, methods=("bekkers_pi",))[
        "pressure_on_actor__bekkers_pi"
    ].to_numpy()
    geometry = resolve_gk_distribution_geometry(actions, frames)
    want = apply_resolved_gk_geometry(pd.concat([want, geometry], axis=1)).set_index("action_id")
    for col in (
        "possession_id",
        "pressure",
        "is_gk_distribution",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
        "xt_gk_origin_x",
        "xt_gk_origin_y",
        "xt_gk_dest_x",
        "xt_gk_dest_y",
        "xt_gk_origin_source",
        "xt_gk_dest_source",
        "gk_geometry_source",
    ):
        pd.testing.assert_series_equal(by_id[col], want.loc[by_id.index, col], check_names=False, obj=col)
    assert (by_id["action_type"] == by_id["type_id"].map(dict(enumerate(spadlconfig.actiontypes)))).all()
    assert (by_id["action_result"] == by_id["result_id"].map(dict(enumerate(spadlconfig.results)))).all()


def test_a_nan_time_row_is_dropped():
    actions, frames = trusted_match()
    actions.loc[actions["action_id"] == 4, "time_seconds"] = np.nan
    cohort = build_retention_cohort(actions, frames, provider="gradientsports")
    assert 4 not in set(cohort["action_id"]) and len(cohort) == len(actions) - 1


def test_an_infinite_time_row_is_dropped_like_a_nan_time_row():
    """An infinite time is no clock either: the cohort and the resolver select the same timed rows, so the shared
    links bind, and the row leaves the cohort."""
    actions, frames = trusted_match()
    actions.loc[actions["action_id"] == 4, "time_seconds"] = np.inf
    cohort = build_retention_cohort(actions, frames, provider="gradientsports")
    assert 4 not in set(cohort["action_id"]) and len(cohort) == len(actions) - 1


def _module_imports(path: pathlib.Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_train_gk_retention_reads_no_databricks():
    from scripts._input_contract import code_closure

    root = pathlib.Path(__file__).resolve().parents[2]
    closure = code_closure("scripts.train_gk_retention")
    assert closure, "the closure is empty"
    for rel in closure:
        imports = _module_imports(root / rel)
        assert not any("_loader_databricks" in n for n in imports), f"{rel} imports _loader_databricks"
        assert "_loader_databricks" not in pathlib.Path(rel).name


def test_train_gk_retention_reads_the_tracking_corpus_not_pining(tmp_path):
    import json

    from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
    from tests.scripts._parity import run_serial
    from tests.scripts._refuse_pining import refusing_env

    module = "scripts.train_gk_retention"
    data = TOY_BUILDERS[module](tmp_path / "data")
    out = tmp_path / "out"
    run_serial(module, tmp_path / "s", data, list(TOY_PARAMS[module]), out, env=refusing_env(tmp_path))
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["provider"] == "gradientsports" and metrics["n_games"] >= 2
    assert {"model.json", "SHA256SUMS", "metrics.json", "MODEL_CARD.md"} <= {p.name for p in out.iterdir()}
