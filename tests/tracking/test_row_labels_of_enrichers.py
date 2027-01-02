"""A public function of ``tracking`` gives each action its own values, whatever the row labels are (ADR-155, rule 9).

Two rows share a label after a plain ``pd.concat`` of two matches, and after a sort the labels are 0 to n-1 in another
order. The calls of the enrichers are those of the catalogue, and the functions with one value for each action come from
their signatures, so a new one comes into this test by itself. The state functions have their test in
``test_frame_aware_xfns_dup_action_id.py``."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest

import silly_kicks.atomic.tracking.features as atomic_features
from silly_kicks import tracking
from tests.id_gate.test_missing_value_gate import _norm
from tests.tracking._add_star_catalogue import _fresh_xt, purity_entries

pytestmark = pytest.mark.filterwarnings("ignore::silly_kicks.tracking.SyntheticEPVWarning")

CALLS = {f"{name} {variant}": (build, call) for name, all_ in purity_entries().items() for variant, build, call in all_}


def _of_an_action() -> Iterator[tuple[str, tuple[Callable[[], Any], Callable[[Any], Any]]]]:
    """The public functions with one value for each action, and the two with a table, on the scene of an enricher."""
    for pkg, (name, fn) in ((p, item) for p in (tracking, atomic_features) for item in vars(p).items()):
        if name.startswith(("_", "add_")) or not inspect.isfunction(fn) or not fn.__module__.startswith(pkg.__name__):
            continue
        sig = inspect.signature(fn)
        needed = [p for p, v in sig.parameters.items() if v.default is v.empty]
        a_table = name in ("compute_shot_goalmouth", "run_tracking_features")
        if name == "resolve_intended_receiver":  # its labels are the action_id
            continue
        if needed not in (["actions", "frames"], ["actions", "frames", "xt"]) or not (
            a_table or "Series" in str(sig.return_annotation)
        ):
            continue
        kind = {"shot": "shot_goalmouth", "compute": "shot_goalmouth", "das": "das"}.get(
            name.split("_")[0], "gk_influence"
        )
        build = next(v[0] for k, v in CALLS.items() if k.startswith(f"tracking:add_{kind} "))

        def scene(build: Any = build) -> list[Any]:  # the columns of both forms of an action
            a, frames, *_ = build()
            delta = {"dx": a["end_x"] - a["start_x"], "dy": a["end_y"] - a["start_y"]}
            return [a.assign(x=a["start_x"], y=a["start_y"], **delta), frames]

        yield f"{pkg.__name__}.{name}", (scene, lambda t, fn=fn, xt=needed[2:]: fn(*t, *(_fresh_xt() for _ in xt)))


CALLS |= dict(_of_an_action())


#: Neighbours share a label; two tables of a plain ``pd.concat``; a sorted table.
LABELS: tuple[Callable[[np.ndarray], np.ndarray], ...] = (
    lambda row: row // 2,
    lambda row: row % ((len(row) + 1) // 2),
    lambda row: row ^ 1,
)


def _run(name: str, label: Callable[[np.ndarray], np.ndarray]) -> tuple[Any, list[int]]:
    build, call = CALLS[name]
    actions, *rest = build()
    if len(actions) == 1:  # a second row, so that two rows can share a label
        actions = pd.concat([actions, actions.assign(action_id=actions["action_id"] + 1, type_id=0)])
    labels = label(np.arange(len(actions)))
    out = call([actions.set_axis(labels, axis=0), *rest])
    return out[0] if isinstance(out, tuple) else out, labels.tolist()


@pytest.mark.parametrize("name", CALLS)
def test_an_enricher_takes_a_row_by_its_place(name: str) -> None:
    plain = _run(name, lambda row: row)[0]
    assert pd.DataFrame(plain).notna().any(axis=None), "the scene gives no value"
    fresh = _norm(plain)
    for label in LABELS:
        out, labels = _run(name, label)
        assert out.index.tolist() == labels
        assert _norm(out.reset_index(drop=True)) == fresh
