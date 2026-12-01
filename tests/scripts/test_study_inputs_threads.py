"""Packed study units run on threads of one worker; they materialize the shared study inputs ONCE.

The xShot and xCross trainers keep the prep FileSet's materialized inputs in a worker-level cache (``_inputs``,
held by ``scripts._two_arm_trainer`` since 4.146.0). Two
unit threads that arrive together must not both materialize it, nor see the cache cleared under them.
"""

from __future__ import annotations

import threading
import time
import types

import pytest


@pytest.mark.parametrize("module", ["scripts.train_xshot_occurrence", "scripts.train_xcross_attempt"])
def test_two_unit_threads_materialize_the_study_inputs_once(module, monkeypatch):
    import importlib

    import scripts._stages as stages
    import scripts._study_shared as shared
    import scripts._two_arm_trainer as tat

    mod = importlib.import_module(module)
    monkeypatch.setattr(tat, "_INPUTS", {})  # the cache lives in the shared trainer module since 4.146.0
    calls: list[str] = []

    def slow_materialize(ctx, stage, key, root):
        calls.append(stage)
        time.sleep(0.2)  # long enough for the second thread to arrive while the first materializes

    monkeypatch.setattr(stages, "materialize_fileset", slow_materialize)
    monkeypatch.setattr(shared, "load_study_inputs", lambda root: ("inputs", str(root)))
    ctx = types.SimpleNamespace(tokens={"prep": "tok-1"})
    got: list[object] = []
    threads = [threading.Thread(target=lambda: got.append(mod._inputs(ctx))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert calls == ["prep"]  # one materialization for both units
    assert len(got) == 2 and got[0] == got[1]
