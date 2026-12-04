"""The shared ADR-128 pipeline of the five Stage-B ghost-GK prod probes (refit 4.144.0, owner ruling 25).

Each probe (``12_prod_probe1.py`` .. ``12_prod_probe5.py``) times and memory-profiles the leaf-matching / KDE density
path of the legacy FULL ghost-GK artifact (``ghost_gk_v1``: ``rfcde_weights.npz`` with the per-sample training
arrays, and the ``_feature_cache`` its queries come from). Since refit 4.144.0 that artifact is the private dataset
``ghost_gk_full`` (its files at the dataset root); before, the probes read it from a DGX home folder. A probe is one
unit: the declared files are read whole under the dataset read gate into a temporary copy of the artifact folder,
the probe's ``run(art)`` prints what the DGX run printed, and the printed text is the output (``probe.out``). Its
timing and memory lines measure the machine, so a golden compare leaves them out.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
from collections.abc import Callable
from pathlib import Path

from scripts._stages import FileSet, Param, Pipeline, Stage

#: The artifact files a probe reads: the model (SHA256SUMS names the npz and the metadata) and the query features.
ARTIFACT_FILES = ("SHA256SUMS", "metadata.json", "rfcde_weights.npz", "_feature_cache/features.parquet")


def materialize(data_root, dataset: str | None, dest: Path) -> Path:
    """The artifact folder under ``dest``: each of `ARTIFACT_FILES` read whole under the read gate."""
    from scripts._driver_sources import dataset_dir, read_dataset_bytes

    root = dataset_dir(data_root, dataset)
    for rel in ARTIFACT_FILES:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(read_dataset_bytes(root / rel))
    return dest


def probe_pipeline(name: str, module: str, run: Callable[[Path], None]) -> Pipeline:
    """The one-unit pipeline of a probe: ``run(art)`` on the materialized artifact, its printed text the output."""

    def work(key, ctx) -> FileSet:
        with tempfile.TemporaryDirectory() as tmp:
            art = materialize(ctx.data_root, ctx.params["dataset"], Path(tmp) / "ghost_gk_v1")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run(art)
        text = buf.getvalue()
        print(text, end="")  # the job log keeps what the DGX terminal showed
        return FileSet({"probe.out": text.encode("utf-8")})

    return Pipeline(
        name=name,
        module=module,
        params=(Param("dataset", str, "ghost_gk_full", help="the private dataset of the full ghost-GK artifact"),),
        stages=(
            Stage(
                name="probe",
                units=lambda ctx: ["only"],
                work=work,
                reduce=lambda r, ctx: r["only"],
                uses_dataset=True,
                dataset_files=lambda ctx: ARTIFACT_FILES,
            ),
        ),
        output="probe",
    )
