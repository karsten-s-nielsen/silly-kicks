"""The goldens of the HF move (refit 4.144.0): each entry point's CURRENT main on its fixture.

    python -m tests.scripts._moved_goldens <entry point>

runs the entry point's main (before its conversion) on its fixture through the fake pining source and writes
``tests/scripts/goldens/<entry point>/`` (`_moved_harness.write_golden`). After the conversion the main is the
pipeline's, so a golden is made once, from the tree its ``RECORD.json`` names. `ENTRIES` is also what each pipeline
test reads: the same fixture and the pipeline's own arguments.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

import pandas as pd

from tests.scripts import _moved_harness as H


@dataclasses.dataclass(frozen=True)
class Entry:
    module: str
    #: The current main's arguments (``{out}`` is the output folder, ``{data}`` the toy tree's data root).
    old_argv: tuple[str, ...]
    #: The output files compared.
    files: tuple[str, ...]
    #: The file (one of ``files``) that holds what the current main PRINTS, when its output is its stdout.
    stdout: str | None = None
    #: Output keys left out of the compare beyond the provenance keys: a field that names a local path of the run.
    ignore: tuple[str, ...] = ()
    #: Golden file names for output files whose own name the repository ignores (e.g. ``pass_scores.parquet``,
    #: never committed because the real table holds raw owner-tier positions; the golden is toy data).
    alias: tuple[tuple[str, str], ...] = ()
    #: Regular expressions of text-file lines left out of the compare: a line that prints the run's commit.
    ignore_lines: tuple[str, ...] = ()
    #: The pipeline's name of an output file the current main wrote under another name (e.g. a flat ``model.json``
    #: for the current main's ``weights/model.json``).
    pipeline_names: tuple[tuple[str, str], ...] = ()
    #: Lays out, under the data root, what the current main reads beyond the toy tree (e.g. a local cache folder in
    #: the file names it reads); only the golden run calls it.
    prepare: Callable[[pathlib.Path], None] | None = None
    #: Derives, after the current main ran, the files to compare from what it wrote into ``{out}`` -- for a main
    #: that wrote only per-match shards: their rows concatenated in key order (only the golden run calls it).
    collect: Callable[[pathlib.Path], None] | None = None
    #: The relative tolerance of this entry's golden compare, with its cause (``rtol_cause``). 0 = BITWISE, the rule
    #: (refit spec section 9: the author sets no tolerance). Owner ruling 2026-11-23: 1e-9 for an entry whose ONLY
    #: machine-to-machine difference is a float that comes from an iterative fit; each such entry carries its cause
    #: here and in the ledger, and is reported to the owner (`test_moved_entry_points` pins the set).
    rtol: float = 0.0
    rtol_cause: str = ""
    #: The staged tree the fake pining source serves for the current main, when it is not the pipeline's
    #: ``--dataset`` (a pipeline that reads raw files, whose current main loaded converted matches).
    old_dataset: str | None = None
    #: What the current main is when it is not the main of ``made_from_tree``: an entry point that this refit changed
    #: before its conversion (the golden holds that changed behavior, which the conversion must keep).
    main_note: str = ""
    #: The directory the current main runs in (``{data}`` is the toy tree's data root), when it resolves a path of
    #: its input against the current directory; only the golden run uses it.
    cwd: str | None = None
    #: Run the current main as a SCRIPT in a subprocess with ``HOME`` set to the data root (`_run_as_script`): a main
    #: that reads a folder under the home directory and is no importable module (owner ruling 25: the ghost-GK probes).
    script: bool = False
    #: Extra environment of the current main's run (in process or as a script): ``{data}`` is the toy tree's data
    #: root, ``{PATH}`` the current ``PATH`` (e.g. a fake ``curl`` put first on it, an offline pining manifest).
    env: tuple[tuple[str, str], ...] = ()
    #: Further invocations of the current main, in order, after ``old_argv`` (same placeholders): a main run as
    #: separate passes (``--pass map`` then ``--pass reduce``).
    passes: tuple[tuple[str, ...], ...] = ()
    #: The toy's key in `_toy_corpora.TOY_BUILDERS` when it is not the module (a second fixture of one module).
    toy: str = ""

    @property
    def toy_key(self) -> str:
        return self.toy or self.module

    @property
    def new_argv(self) -> tuple[str, ...]:
        """The pipeline's arguments: the entry's toy parameters (`_toy_corpora.TOY_PARAMS`)."""
        from scripts._toy_corpora import TOY_PARAMS

        return tuple(TOY_PARAMS[self.module])

    @property
    def dataset(self) -> str:
        argv = list(self.new_argv)
        return argv[argv.index("--dataset") + 1]

    def fixture(self, data_root: pathlib.Path) -> pathlib.Path:
        """The entry's toy tree under ``data_root`` (`_toy_corpora.TOY_BUILDERS`)."""
        from scripts._toy_corpora import TOY_BUILDERS

        return TOY_BUILDERS[self.toy_key](data_root)


def _cache_without_extensions(dataset: str, cache: str):
    """A golden-run step: the raw toy ``dataset`` as a pining cache folder ``<data>/<cache>/<provider>/<match>/``
    whose file names carry no extension (``<provider>_<match>_<role>``, the cache names before
    `_loader_pining._dest_name` kept the artifact's extension), which is what the current mains of the raw readers
    read. Same bytes as the staged files."""

    def prepare(data_root: pathlib.Path) -> None:
        from scripts._driver_sources import staged_raw_refs
        from scripts._raw_build import raw_role

        for ref in staged_raw_refs(data_root, dataset):
            dest = data_root / cache / ref.provider / ref.game
            dest.mkdir(parents=True, exist_ok=True)
            for rel in ref.files:
                role = raw_role(ref.provider, rel.rsplit("/", 1)[1])
                (dest / f"{ref.provider}_{ref.game}_{role}").write_bytes((data_root / dataset / rel).read_bytes())

    return prepare


def _f1b_float64_corpus(dataset: str, folder: str):
    """A golden-run step for `measure_f1b_feature_delta`'s current main, which reads a FLOAT64-stored frame corpus
    (``<data>/<folder>/<stem>.parquet`` with ``_actions/`` and ``_home/`` beside): every idsse match of the raw toy
    ``dataset`` that has all its build files, built by the loader's own `_build_match` with the frame storage dtype
    patched to float64 (owner ruling 17: the one value, ``schema.FRAME_FLOAT_STORAGE_DTYPE``) -- the frames the
    pipeline's units build. A match without its tracking is left out, as a frame corpus has no frames for it."""

    def prepare(data_root: pathlib.Path) -> None:
        from scripts._driver_sources import raw_build_paths, staged_raw_refs
        from scripts._raw_build import _build_match, raw_role_files
        from silly_kicks.tracking import schema

        roles = ("events", "metadata", "tracking")
        dest = data_root / folder
        for side in ("_actions", "_home"):
            (dest / side).mkdir(parents=True, exist_ok=True)
        stored = schema.FRAME_FLOAT_STORAGE_DTYPE
        schema.FRAME_FLOAT_STORAGE_DTYPE = "float64"
        try:
            for ref in staged_raw_refs(data_root, dataset, provider="idsse"):
                names = [f.rsplit("/", 1)[1] for f in ref.files]
                if len(raw_role_files(ref.provider, names, roles)) != len(roles):
                    continue
                paths = raw_build_paths(data_root, dataset, ref, roles=roles)
                actions, frames, home, _area, _report = _build_match("idsse", ref.game, paths, None)
                frames.to_parquet(dest / f"{ref.stem}.parquet", index=False)
                actions.to_parquet(dest / "_actions" / f"{ref.stem}.parquet", index=False)
                (dest / "_home" / f"{ref.stem}.json").write_text(json.dumps({"home_team_id": home}), encoding="utf-8")
        finally:
            schema.FRAME_FLOAT_STORAGE_DTYPE = stored

    return prepare


def _flat_frames_folder(dataset: str, folder: str):
    """A golden-run step: the staged tracking toy ``dataset`` as the folder a frames-reading main walks,
    ``<data>/<folder>/<stem>.parquet`` with ``_actions/`` and ``_home/`` beside (the same bytes). The staged tree
    itself also holds ``reports.parquet``-style tables at its top, which such a main would read as frames."""

    def prepare(data_root: pathlib.Path) -> None:
        import shutil

        src, dest = data_root / dataset, data_root / folder
        dest.mkdir(parents=True, exist_ok=True)
        for shard in sorted((src / "shards").glob("*/*.parquet")):
            shutil.copyfile(shard, dest / shard.name)
        for side in ("_actions", "_home"):
            shutil.copytree(src / side, dest / side)

    return prepare


def _predval_old_inputs(data_root: pathlib.Path) -> None:
    """A golden-run step for the TF-60 predictive-validity main: the two inputs it loaded from the arm-values run
    of its time. ``<data>/pv_old/armdrv.py`` is the arm-values driver at 6eee84ce (the main imports its
    ``_load_xt_npz``); ``<data>/pv_old/xt.npz`` is the corpus xT in that driver's format, fit from the toy's events
    as the pipeline's count stage fits it (the units' counts summed in key order)."""
    import importlib.util
    import subprocess

    from scripts._xt_corpus import counts_from_frames, counts_to_frame
    from silly_kicks.xthreat import ExpectedThreat

    old = data_root / "pv_old"
    old.mkdir(parents=True, exist_ok=True)
    repo = pathlib.Path(__file__).resolve().parents[2]
    source = subprocess.run(
        ["git", "show", "6eee84ce:scripts/build_tf60_layer3_arm_values.py"],  # noqa: S607
        cwd=repo, check=True, capture_output=True,
    ).stdout  # fmt: skip
    (old / "armdrv.py").write_bytes(source)
    spec = importlib.util.spec_from_file_location("armdrv_old", old / "armdrv.py")
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    shards = sorted((data_root / "toypv_ev" / "shards").glob("*/*.parquet"))
    frames = [counts_to_frame(ExpectedThreat(l=16, w=12).zone_counts(pd.read_parquet(s))) for s in shards]
    total = counts_from_frames(frames, l=16, w=12)
    xt = ExpectedThreat(l=16, w=12).fit_from_counts(**total.as_fit_kwargs())
    driver._dump_xt_npz(xt, [s.stem for s in shards], old / "xt.npz")


def _pin_toy_open_data(data_root: pathlib.Path) -> None:
    """The current main lists competitions and matches through statsbombpy BEFORE its first pinned fetch: pin
    statsbombpy to the toy server first (in this process, where the main then runs), so every read is the toy's."""
    from scripts._sb_open_data import pin_open_data_revision

    pin_open_data_revision()


def _concat_shards(name: str) -> Callable[[pathlib.Path], None]:
    """A ``collect`` for a main that wrote ``{out}/shards/<generation>/<key>.parquet``: the non-empty shards
    concatenated in key order (the pipeline's sorted-key reduce) into ``{out}/<name>``."""

    def collect(out: pathlib.Path) -> None:
        parts = [pd.read_parquet(f) for f in sorted((out / "shards").glob("*/*.parquet"), key=lambda f: f.stem)]
        pd.concat([x for x in parts if len(x)], ignore_index=True).to_parquet(out / name, index=False)

    return collect


def _out_folder(data_root: pathlib.Path) -> None:
    """Create ``{out}`` (`make` lays out ``<tmp>/data`` and ``<tmp>/out``) for a main that writes into it unmade."""
    (data_root.parent / "out").mkdir(parents=True, exist_ok=True)


def _ghost_home(data_root: pathlib.Path) -> None:
    """The toy full ghost-GK artifact where the probes' DGX scripts read it: ``$HOME/Development/sk_stageB_448/
    ghost_full/ghost_gk_v1`` (`_run_as_script` sets ``HOME`` to the data root)."""
    import shutil

    shutil.copytree(data_root / "toyghost", data_root / "Development" / "sk_stageB_448" / "ghost_full" / "ghost_gk_v1")


def _run_as_script(e: Entry, argv: list[str], data: pathlib.Path, out: pathlib.Path) -> None:
    """The current main as a script, in a subprocess with ``HOME`` = the data root; ``e.stdout`` captures what it
    printed. A main that exits non-zero leaves no golden."""
    repo = pathlib.Path(__file__).resolve().parents[2]
    src = repo / (e.module.replace(".", "/") + ".py")
    env = {**os.environ, "HOME": str(data), "PYTHONPATH": str(repo)}  # the entry's `env` is already set (`make`)
    p = subprocess.run(  # noqa: S603 -- the repository's own entry point, by its fixed path
        [sys.executable, str(src), *argv], env=env, cwd=repo, capture_output=True, text=True, check=False
    )
    if p.returncode != 0:
        raise RuntimeError(f"{e.module}: the current main exited {p.returncode}; no golden: {p.stderr[-2000:]}")
    if e.stdout:
        (out / e.stdout).parent.mkdir(parents=True, exist_ok=True)
        (out / e.stdout).write_text(p.stdout, encoding="utf-8", newline="\n")


def _stage1_store(data_root: pathlib.Path) -> None:
    """The current main of `check_stage1_argmax` reads the PRIOR Stage-1 Optuna store (``s1.db``, its completed
    trials) and the ``carrier_best.json`` beside it: build both from the toy's Stage-1 run."""
    import json

    import optuna

    from scripts._toy_corpora import STAGE1_TOY_BEST, STAGE1_TOY_TRIALS

    d = data_root / "s1"
    d.mkdir()
    (d / "carrier_best.json").write_text(json.dumps(STAGE1_TOY_BEST), encoding="utf-8")
    study = optuna.create_study(storage=f"sqlite:///{d / 's1.db'}", direction="maximize")
    dist: dict[str, optuna.distributions.BaseDistribution] = {  # create_trial's dict is invariant in its values
        "beta": optuna.distributions.FloatDistribution(0.0, 1.0),
        "gamma": optuna.distributions.FloatDistribution(0.0, 5.0),
    }
    for tr in STAGE1_TOY_TRIALS:
        study.add_trial(
            optuna.trial.create_trial(
                params={"beta": tr["beta"], "gamma": tr["gamma"]}, distributions=dist, value=tr["value"]
            )
        )


def _pr5_baseline(data_root: pathlib.Path) -> None:
    """The current main of `measure_covariate_invariance` reads ``--baseline-tree``: the checkout of ADR-051 PR 5's
    parent, made as its usage says (``git archive``). Self-contained: the golden run swaps in the 6eee84ce module,
    which has no `baseline_tree`."""
    import io
    import tarfile

    repo = pathlib.Path(__file__).resolve().parents[2]
    archive = subprocess.run(  # noqa: S603 -- git archive of a fixed commit of this repository
        ["git", "-C", str(repo), "archive", "--format=tar", "ebc5dabec26a6e7c2bdbd39de0cc860524b90d9b"],  # noqa: S607
        capture_output=True,
        check=True,
    ).stdout
    (data_root / "baseline").mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(data_root / "baseline", filter="data")


#: The fake ``curl`` of the SkillCorner public matches (`_fake_skillcorner_curl`): the pining API's URL paths, served
#: from the toy snapshot ``__SNAP__``.
_FAKE_CURL = """import json, pathlib, sys
SNAP = pathlib.Path(r"__SNAP__")
args = sys.argv[1:]
dest = args[args.index("-o") + 1] if "-o" in args else None
path = args[-1].split("/v1/", 1)[1]
if path == "skillcorner/matches":
    listing = json.loads((SNAP / "matches.json").read_text(encoding="utf-8"))
    body = json.dumps({"matches": [{"id": m["id"], "visibility": "public"} for m in listing]}).encode("utf-8")
else:
    _, _, mid, name = path.split("/")
    ext = {"match": ".json", "dynamic_events": ".csv", "tracking_extrapolated": ".jsonl"}[name.split("_", 1)[1]]
    body = (SNAP / "matches" / mid / (name + ext)).read_bytes()
if dest:
    pathlib.Path(dest).write_bytes(body)
else:
    sys.stdout.buffer.write(body)
"""

_GKO_DIR = pathlib.Path(__file__).resolve().parents[2] / "docs" / "research" / "gk-observability"


def _fake_skillcorner_curl(data_root: pathlib.Path) -> None:
    """The current mains of the GK-observability research fetch the public SkillCorner matches with ``curl`` from the
    pining API: a ``curl`` first on ``PATH`` (the entry's ``env``) serves the toy snapshot ``toyscopen`` by the same
    URL paths."""
    bin_dir = data_root / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "fake_curl.py"
    fake.write_text(_FAKE_CURL.replace("__SNAP__", str(data_root / "toyscopen")), encoding="utf-8")
    sh = bin_dir / "curl"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n', encoding="utf-8")
    sh.chmod(0o755)


def _research_csvs(*names: str) -> Callable[[pathlib.Path], None]:
    """The tables a GK-observability main wrote beside itself (its own folder), copied into ``{out}``."""

    def collect(out: pathlib.Path) -> None:
        for name in names:
            shutil.copyfile(_GKO_DIR / name, out / name)

    return collect


def _gi_manifest_and_cache(data_root: pathlib.Path) -> None:
    """The current main of `validate_gk_decision` lists the SkillCorner GI matches from the pining manifest (offline:
    ``$SILLY_KICKS_PINING_MANIFEST_DIR/skillcorner/matches.json``) and reads each match's events and roster from its
    ``--cache-dir`` when present: both built from the toy raw tree (``toygdraw``), in its stem order, under the
    artifact names the canonical schema uses."""
    import json

    raw = data_root / "toygdraw" / "skillcorner"
    matches = []
    for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
        mid, artifacts = folder.name, {}
        cache = data_root / "gi_cache" / mid
        cache.mkdir(parents=True)
        for f in sorted(folder.iterdir()):
            name = f.name.removeprefix(f"skillcorner_{mid}_")
            role = "events" if name.startswith("dynamic_events") else "metadata"
            artifacts[role] = f"{mid}_{name}"
            shutil.copyfile(f, cache / artifacts[role])
        matches.append({"id": mid, "artifacts": artifacts})
    (data_root / "manifest" / "skillcorner").mkdir(parents=True)
    (data_root / "manifest" / "skillcorner" / "matches.json").write_text(json.dumps({"matches": matches}))


def _pin_toy_statsbombpy(data_root: pathlib.Path) -> None:
    """The current main of `validate_shot_goalmouth_sb` calls ``statsbombpy`` directly: its open-data URLs are pinned
    to the toy open-data server of this run (``$SILLY_KICKS_OPEN_DATA_BASE``) before it runs."""
    from scripts._sb_open_data import pin_open_data_revision

    pin_open_data_revision()


#: The current main of `derive_coordination_params`: every pass's arguments.
_D1_ARGS = ("--out", "{out}", "--providers", "skillcorner,gradientsports,idsse", "--allow-dirty")

#: The current main of `calibrate_coordination`: layer a for each preparation level (the baseline first, then the
#: ten off-baseline levels of its SWEEP), then b, joint and confirm, on the toy derive_coordination_params run's
#: derivation.json.
_D2_ARGS = (
    *_D1_ARGS[:-1],
    "--derivation",
    "{data}/_campaign/toycoord-1111111-derive_coordination_params-owner/derivation.json",
    "--allow-dirty",
)
_D2_LEVELS = (
    *(f"butterworth_cutoff_hz={v}" for v in (0.5, 0.67, 0.8, 1.25, 1.5, 2.0)),
    *(f"max_detection_gap_s={v}" for v in (0.5, 0.75, 1.5, 2.0)),
)


#: The current main of `validate_team_coordination`: every pass's arguments (the toy derive_coordination_params run's
#: derivation.json). SkillCorner + IDSSE only: the current main asks Gradient Sports for a ball_state it does not record
#: (ADR-130), so its stoppage pass fails on every Gradient Sports match (owner ruling 31, 2026-11-23, changes that path;
#: its own tests pin it).
_TEAM_COORD_ARGS = (
    "--out",
    "{out}",
    "--providers",
    "skillcorner,idsse",
    "--in-package-params",
    "--derivation",
    "{data}/_campaign/toycoord-1111111-derive_coordination_params-owner/derivation.json",
    "--allow-dirty",
)


#: Where the current mains of the three xT-GK v2 reports write them (inside the repository).
_XTGK_DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs" / "research" / "xtgk_v2_construct_validity"
#: The report file's bytes before a golden run (``None``: absent), so `_xtgk_report` restores the repository.
_XTGK_SNAPSHOT: dict[pathlib.Path, bytes | None] = {}
#: The cohort of each provider under the name the gate's current main gives it.
_XTGK_GATE_COHORTS = {"wc2022": "gradientsports", "rm": "skillcorner"}


def _xtgk_legacy(cohort: pd.DataFrame, provider: str) -> pd.DataFrame:
    """A toy cohort run's table with the lakehouse-only columns the current mains read: the v1 ``xt_gk`` (NaN: v1 is
    retired, so the toy leaves it unscored), ``ood_flag`` (certified on Gradient Sports only, as the marts were) and the
    per-shot interval ``xg_ci_low`` / ``xg_ci_high`` (the xG -/+ 0.02)."""
    import numpy as np

    return cohort.assign(
        xt_gk=np.nan,
        ood_flag=provider != "gradientsports",
        xg_ci_low=cohort["xg"] - 0.02,
        xg_ci_high=cohort["xg"] + 0.02,
    )


def _xtgk_cache(report: str | None = None, *, gate: bool = False):
    """A golden-run step for the four xT-GK mains: their ``--cohort-cache`` files from the toy cohort runs
    (`_toy_corpora._write_xtgk_cohort_run`), each with the lakehouse-only columns (`_xtgk_legacy`): one
    ``cache/cohort.parquet`` (Gradient Sports), or for the gate both cohorts as ``cache/<name>_actions.parquet`` and
    ``cache/<name>_shot_xg.parquet``. ``report`` names the repository file the main writes, snapshotted first."""

    def prepare(data_root: pathlib.Path) -> None:
        from scripts._toy_corpora import _XTGK_ENTRY_RUNS

        cache = data_root / "cache"
        cache.mkdir(parents=True, exist_ok=True)

        def legacy(provider: str) -> pd.DataFrame:
            run = data_root / "_campaign" / _XTGK_ENTRY_RUNS[provider]
            return _xtgk_legacy(pd.read_parquet(run / "cohort.parquet"), provider)

        if gate:
            for name, provider in _XTGK_GATE_COHORTS.items():
                actions = legacy(provider)
                actions.to_parquet(cache / f"{name}_actions.parquet", index=False)
                shots = actions[actions["xg"].notna()]
                cols = ["data_source", "xg", "ood_flag", "xg_ci_low", "xg_ci_high"]
                shots[cols].reset_index(drop=True).to_parquet(cache / f"{name}_shot_xg.parquet", index=False)
        else:
            legacy("gradientsports").to_parquet(cache / "cohort.parquet", index=False)
        if report is not None:
            path = _XTGK_DOCS / report
            _XTGK_SNAPSHOT[path] = path.read_bytes() if path.is_file() else None

    return prepare


def _xtgk_report(report: str):
    """A golden-run step: the report the current main wrote into the repository, copied into ``{out}`` (the part it
    APPENDED when it appends: the keeper report), then the repository file restored to its bytes before the run."""

    def collect(out: pathlib.Path) -> None:
        path = _XTGK_DOCS / report
        before = _XTGK_SNAPSHOT.pop(path)
        written = path.read_bytes()
        appended = before is not None and written.startswith(before) and len(written) > len(before)
        (out / report).write_bytes(written[len(before) :] if appended and before is not None else written)
        if before is None:
            path.unlink()
        else:
            path.write_bytes(before)

    return collect


#: The lines of the three xT-GK v2 reports and their stdout that the spec's output changes remove or reword (the
#: library xG spec, section 5.6, item 4, ruled by the owner: the v1 baseline leaves), the "wrote <path>" line,
#: and blank lines (layout only: a removed v1 line leaves its blank neighbour behind in the golden).
_XTGK_V1_LINES = (
    r"^\| v1_stored",
    r"^\| xt_gk_v2 \(on v1-covered rows\)",
    r"^\*\*v2 vs v1",
    r"^\| v1 \(c\.xt_gk\)",
    r"^  v1_stored:",
    r"^  v2_on_v1_rows:",
    r"^  v2 ICC=",
    r"^> GK-distribution-domain eval",
    r"^wrote ",
    r"^\s*$",
)


ENTRIES: dict[str, Entry] = {
    "derive_opengoal_range": Entry(
        "scripts.derive_opengoal_range",
        ("--out", "{out}", "--providers", "gradientsports", "--allow-dirty"),
        ("opengoal_distribution.json",),
    ),
    "tune_structural_pass_sigma": Entry(
        "scripts.tune_structural_pass_sigma",
        ("3", "--shard-dir", "{out}/shards"),
        ("tune_structural_pass_sigma.out",),
        stdout="tune_structural_pass_sigma.out",
    ),
    "build_rq_pass_scores": Entry(
        "scripts.build_rq_pass_scores",
        (
            "--out",
            "{out}",
            "--shard-root",
            "{out}/shards",
            "--allow-dirty",
            "--min-passes",
            "1",
            "--min-completed",
            "1",
        ),
        ("pass_scores.parquet", "manifest.json"),
        alias=(("pass_scores.parquet", "pass_scores.toy.parquet"),),
    ),
    "run_signoff_power": Entry(
        "scripts.run_signoff_power",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("metrics.json",),
    ),
    "build_layer2_spells": Entry(
        "scripts.build_layer2_spells",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("layer2_spells.parquet", "layer2_spells_manifest.json"),
        ignore=("spells_path", "commits_seen", "generations_seen"),
    ),
    "measure_ball_contact_validation": Entry(
        "scripts.measure_ball_contact_validation",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("metrics.json", "report.md"),
    ),
    "validate_xs_probe": Entry(
        "scripts.validate_xs_probe",
        ("--out", "{out}", "--variant", "both", "--allow-dirty"),
        ("metrics.json", "report.md"),
        ignore=("lock_commit",),
        ignore_lines=(r"^\*\*Lock commit:\*\*",),
    ),
    "validate_xshot_causal": Entry(
        "scripts.validate_xshot_causal",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("metrics.json", "report.md"),
        main_note=(
            "the main of made_from_tree with owner ruling 78's one change: _sensitivity_block reports the library's "
            "DegenerateBootstrapError as the block's status. On the regenerated idsse half (owner rulings 76, 77) the "
            "causal toy holds a few treated rows, and a seeded bootstrap resample holds none"
        ),
    ),
    "validate_xcross_causal": Entry(
        "scripts.validate_xcross_causal",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("metrics.json", "report.md"),
        main_note=(
            "the main of made_from_tree with owner ruling 78's one change: _sensitivity_block reports the library's "
            "DegenerateBootstrapError as the block's status. On the regenerated idsse half (owner rulings 76, 77) the "
            "causal toy holds a few treated rows, and a seeded bootstrap resample holds none"
        ),
    ),
    "build_gkdv_arm_values": Entry(
        "scripts.build_gkdv_arm_values",
        ("--out", "{out}", "--providers", "gradientsports", "--allow-dirty"),
        ("arm_values_delta_das.parquet", "arm_values_manifest.json"),
        ignore=("path", "commits_seen", "generations_seen"),
    ),
    "build_tf60_layer3_arm_values": Entry(
        "scripts.build_tf60_layer3_arm_values",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("layer3_arm_values.parquet", "layer3_arm_values_manifest.json"),
        ignore=("path", "commits_seen", "generations_seen"),
    ),
    "build_tf19_instrument_responsiveness": Entry(
        "scripts.build_tf19_instrument_responsiveness",
        ("--out", "{out}", "--providers", "idsse", "--allow-dirty"),
        ("metrics.json",),
    ),
    "measure_cover_shadow_argmax_agreement": Entry(
        "scripts.measure_cover_shadow_argmax_agreement",
        (
            "--out",
            "{out}/agreement.json",
            "--records-out",
            "{out}/records.csv",
            "--provider",
            "idsse",
            "--max-matches",
            "1",
            "--allow-dirty",
        ),
        ("agreement.json", "records.csv"),
    ),
    "measure_gs_shot_distribution": Entry(
        "scripts.measure_gs_shot_distribution",
        ("--out", "{out}", "--providers", "gradientsports", "--allow-dirty"),
        ("metrics.json", "shot_distribution.parquet"),
    ),
    "measure_rc4_orientation": Entry(
        "scripts.measure_rc4_orientation",
        ("--label", "postfix", "--out-dir", "{out}", "--shard-dir", "{out}/shards", "--allow-dirty"),
        ("postfix_measurement.json",),
    ),
    "_pass_completion_pining": Entry(
        "scripts._pass_completion_pining",
        ("--out", "{out}", "--source", "pining", "--providers", "gradientsports", "--allow-dirty"),
        ("metrics.json", "weights/model.json", "weights/SHA256SUMS", "weights/MODEL_CARD.md"),
        alias=(
            ("weights/model.json", "model.json"),
            ("weights/SHA256SUMS", "SHA256SUMS"),
            ("weights/MODEL_CARD.md", "MODEL_CARD.md"),
        ),
        pipeline_names=(
            ("weights/model.json", "model.json"),
            ("weights/SHA256SUMS", "SHA256SUMS"),
            ("weights/MODEL_CARD.md", "MODEL_CARD.md"),
        ),
        # The card prints the training commit and the reproduce command (the moved entry's own command); it now closes
        # with the StatsBomb data credit the current main lacks (owner ruling 22) and its blank separator line.
        ignore_lines=(
            r"records `training_commit`",
            r"Reproduce with `python",
            r"^<!-- generated:data_credit -->",
            r"^$",
        ),
        ignore=("training_commit",),  # the run's commit (provenance)
    ),
    "validate_sb360_licensed_corpus": Entry(
        "scripts.validate_sb360_licensed_corpus",
        ("--fixture-only", "--shard-root", "{out}/shards", "--out", "{out}", "--allow-dirty"),
        ("coverage.parquet", "manifest_all.json"),
    ),
    "validate_territorial_defense": Entry(
        "scripts.validate_territorial_defense",
        ("--out", "{out}", "--allow-dirty"),
        ("metrics.json", "named_defender_signs.parquet"),
    ),
    "build_skillcorner_s1_event_validity": Entry(
        "scripts.build_skillcorner_s1_event_validity",
        ("--out-dir", "{out}", "--shard-root", "{out}/shards", "--allow-dirty"),
        ("verdicts.json", "findings.md"),
        old_dataset="toys1",
    ),
    "build_tf56_positioning_validity": Entry(
        "scripts.build_tf56_positioning_validity",
        ("--out", "{out}", "--providers", "gradientsports", "--sa-iterations", "25", "--allow-dirty"),
        ("metrics.json",),
    ),
    "_tf23b_g1_dump": Entry(
        "scripts._tf23b_g1_dump",
        ("--cache-dir", "{data}/g1_cache", "--out", "{out}"),
        # the frames of the one match that converts, and the printed lines (OK / SKIP / ERROR)
        ("idsse_DFL-MAT-J03WMX.parquet", "dump.out"),
        stdout="dump.out",
        prepare=_cache_without_extensions("toyg1raw", "g1_cache"),
        old_dataset="toyg1raw",
    ),
    "measure_f1b_feature_delta": Entry(
        "scripts.measure_f1b_feature_delta",
        ("--data-dir", "{data}/f1b_corpus", "--out", "{out}", "--allow-dirty"),
        # the per-feature rollup and the per-(match, model, feature) rows it is summed from
        ("metrics.json", "f1b_feature_delta.parquet"),
        # `corpus` is new by owner ruling 17 (what the run measured: N idsse matches, not the 179 of the committed
        # record); the current main has no such key. The pipeline test asserts its text instead.
        ignore=("corpus",),
        prepare=_f1b_float64_corpus("toyg1raw", "f1b_corpus"),
        main_note=(
            "owner ruling 17 (refit 4.144.0): the current main reads a float64 frame corpus that no longer exists "
            "(ADR-106 stores float32); its input here is the toy's raw idsse match built by the loader with the frame "
            "storage dtype patched to float64 -- what the pipeline builds in its units"
        ),
        rtol=1e-8,
        rtol_cause=(
            "owner ruling 70 (2026-11-26): the outputs are DIFFERENCES of near-equal features (the float64 arm minus "
            "the float32 arm), so a platform math-library last-bit difference in a feature (CPU_LAST_BIT_RTOL's cause) "
            "is amplified relative to the small delta. Measured, the same golden made on Windows x86 and on the DGX "
            "aarch64: every integer (statuses, n_rows, n_gt_atol) and the moved-feature lists equal; 19 float leaves "
            "differ, max relative 1.55e-9, max absolute 2.8e-14"
        ),
    ),
    "_tf23b_g1_compare": Entry(
        "scripts._tf23b_g1_compare",
        ("--base", "{data}/g1_old/base", "--tree", "{data}/g1_old/tree"),
        ("compare.out",),  # the old main only prints
        stdout="compare.out",
        old_dataset="_campaign",  # no staged dataset: the old main reads the two folders
    ),
    "audit_velocity_fixtures": Entry(
        "scripts.audit_velocity_fixtures",
        ("--out", "{out}/velocity_audit.json", "--tests-root", "{data}/audit_tree/tests"),
        ("velocity_audit.json", "counts.json"),
        stdout="counts.json",  # the current main prints the counts
        old_dataset="_campaign",  # no staged dataset
        cwd="{data}/audit_tree",  # the current main opens each candidate file under the current directory
    ),
    "tf60_construct_validity_anchor": Entry(
        "docs.research.tf60_layer3_construct_validity.harness.construct_validity_anchor",
        (
            "--arm-values",
            "{data}/_campaign/tf60arm",
            "--keeper-names-json",
            "docs/research/tf60_layer3_construct_validity/harness/named_keepers.json",
        ),
        ("construct_findings.json",),
        stdout="construct_findings.json",  # the current main prints its result
        # the pipeline adds the arm-values run's provenance (the committed findings carry it; the main did not)
        ignore=("provenance",),
        old_dataset="_campaign",
    ),
    "measure_box_constant_delta": Entry(
        "scripts.measure_box_constant_delta",
        ("--data-dir", "{data}/bcd_frames", "--out", "{out}", "--allow-dirty"),
        ("metrics.json", "box_constant_delta.parquet"),
        prepare=_flat_frames_folder("toybcd", "bcd_frames"),
    ),
    "tf60_predictive_validity": Entry(
        "docs.research.tf60_layer3_construct_validity.harness.predictive_validity",
        (
            "--arm-values",
            "{data}/_campaign/tf60armpv/layer3_arm_values.parquet",
            "--xt-npz",
            "{data}/pv_old/xt.npz",
            "--actions-dir",
            "{data}/toypv/_actions",
            "--driver",
            "{data}/pv_old/armdrv.py",
        ),
        ("predval_findings.json",),
        stdout="predval_findings.json",  # the current main prints its result
        prepare=_predval_old_inputs,
        old_dataset="_campaign",  # the current main reads the folders named above
    ),
    "evolve_xsuccess_features": Entry(
        "scripts.evolve_xsuccess_features",
        (
            "--out",
            "{out}/run",
            "--allow-dirty",
            "--competition-id",
            "43",
            "--season-id",
            "106",
            "--candidate",
            "docs/research/xsuccess_vaep_adjusted/evolved_logistic_winner.py",
        ),
        ("fitness.json",),
        stdout="fitness.json",  # the current main prints the fitness of the seed and the candidate
        old_dataset="_campaign",  # open data from the toy server, no staged dataset
    ),
    "validate_match_outcome_calibration": Entry(
        "scripts.validate_match_outcome_calibration",
        ("--out", "{out}", "--folds", "2", "--allow-dirty"),
        ("metrics.json", "per_config_calibration.parquet"),
        old_dataset="_campaign",  # open data from the toy server, no staged dataset
    ),
    "build_sb360_coverage": Entry(
        "scripts.build_sb360_coverage",
        ("--out", "{out}/shards", "--competitions", "72:107", "--allow-dirty"),
        ("coverage.parquet",),
        prepare=_pin_toy_open_data,
        collect=_concat_shards("coverage.parquet"),
        old_dataset="_campaign",  # open data from the toy server, no staged dataset
    ),
    "validate_territory_counterfactual": Entry(
        "scripts.validate_territory_counterfactual",
        ("--out", "{out}", "--n-folds", "2", "--allow-dirty"),
        ("metrics.json", "named_defender_signs.parquet"),
        old_dataset="_campaign",  # open data from the toy server, no staged dataset
    ),
    "headtohead": Entry(
        "scripts.hf_jobs.headtohead",
        (
            "xshot_occurrence",
            "--committed-dir",
            "silly_kicks/tracking/_xshot_weights/default",  # the manifest's xshot_default wheel bundle
            "--fresh-dir",
            "{data}/fresh",
            "--eval-rows",
            "{data}/rows.parquet",
            "--certification",
            "public",
            "--metrics-json",
            "{out}/headtohead.json",
        ),
        ("headtohead.json",),
        # trainer/variant/fresh: the job's own record of what it scored (owner ruling 24). python_version: the CPython
        # patch of the machine that ran it (the goldens job's setup-python is not the DGX's); the platform and the
        # library versions stay compared (the job runs on arm64, uv.lock pins the libraries).
        ignore=("trainer", "variant", "fresh", "python_version"),
        prepare=_out_folder,  # the CLI writes --metrics-json into a folder it does not create
        old_dataset="_campaign",  # no dataset: the CLI reads the two bundle folders and the rows file
    ),
    "12_prod_probe1": Entry(
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe1",
        (),
        ("probe.out",),
        stdout="probe.out",
        ignore_lines=(
            r"^import s ",
            r"^load s ",
            r"^leaf traversal 8q s ",
            r"^leaf_match_weights q=",
        ),  # what measures the machine (time, memory)
        prepare=_ghost_home,
        script=True,  # the probe reads its artifact under the HOME folder
        old_dataset="_campaign",
    ),
    "12_prod_probe2": Entry(
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe2",
        (),
        ("probe.out",),
        stdout="probe.out",
        ignore_lines=(
            r"^peak GB ",
            r"^KDE k=",
            r"^predict_density batch=4 ",
        ),  # what measures the machine (time, memory)
        prepare=_ghost_home,
        script=True,  # the probe reads its artifact under the HOME folder
        old_dataset="_campaign",
    ),
    "12_prod_probe3": Entry(
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe3",
        (),
        ("probe.out",),
        stdout="probe.out",
        ignore_lines=(
            r"^\[A\] ",
            r"^\[B\] peak GB",
        ),  # what measures the machine (time, memory)
        prepare=_ghost_home,
        script=True,  # the probe reads its artifact under the HOME folder
        old_dataset="_campaign",
    ),
    "12_prod_probe4": Entry(
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe4",
        (),
        ("probe.out",),
        stdout="probe.out",
        ignore_lines=(
            r"^parent peak GB",
            r"^\[P\] workers=",
        ),  # what measures the machine (time, memory)
        prepare=_ghost_home,
        script=True,  # the probe reads its artifact under the HOME folder
        old_dataset="_campaign",
    ),
    "12_prod_probe5": Entry(
        "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe5",
        (),
        ("probe.out",),
        stdout="probe.out",
        ignore_lines=(
            r"^peak GB before",
            r"^STOCK _leaf_match_weights",
        ),  # what measures the machine (time, memory)
        prepare=_ghost_home,
        script=True,  # the probe reads its artifact under the HOME folder
        old_dataset="_campaign",
    ),
    "validate_trained_artifact_integrity": Entry(
        "scripts.validate_trained_artifact_integrity",
        (
            "--family",
            "xshot_occurrence",
            "--shipped",
            "silly_kicks/tracking/_xshot_weights/default/metrics.json",
            "--fresh",
            "{data}/fresh/metrics.json",
            "--n-events",
            "21",
            "--fps",
            "10.0",
            "--out",
            "{out}/metrics.json",
            "--allow-dirty",
        ),
        ("metrics.json",),
        prepare=_out_folder,  # the CLI writes --out into a folder it does not create
        old_dataset="_campaign",  # no dataset: the CLI reads the two metrics files
    ),
    "calibrate_xt_bandwidth": Entry(
        "scripts.calibrate_xt_bandwidth",
        (
            "--source",
            "pining",
            "--providers",
            "skillcorner",
            "idsse",
            "--n-trials",
            "3",
            "--store",
            "{out}/xt.db",
            "--report-out",
            "{out}/xt_bandwidth_report",
            "--allow-dirty",
        ),
        ("xt_bandwidth_report.json",),
        # the corpus source (pining -> events_corpus), the run date, the Optuna store's path (a temporary file), and
        # the package version (the golden's main was 4.144.0; a release moves it, never the calibration)
        ignore=("source", "generated_date", "storage", "study_name", "silly_kicks_version"),
        old_dataset="toyxtb",
    ),
    "calibrate_tracking_defaults": Entry(
        "scripts.calibrate_tracking_defaults",
        (
            "--stage",
            "1",
            "--source",
            "pining",
            "--providers",
            "skillcorner",
            "--n-trials",
            "2",
            "--store",
            "{out}/tc.db",
            "--report-out",
            "{out}/calibration_report",
            "--carrier-best",
            "{out}/carrier_best.json",
            "--allow-dirty",
        ),
        ("calibration_report.json", "carrier_best.json"),
        # the corpus source (pining -> tracking_corpus), the run date, the Optuna store's path (a temporary file), and
        # the package version (the golden's main was 4.144.0; a release moves it, never the calibration)
        ignore=("source", "generated_date", "storage", "study_name", "silly_kicks_version"),
        prepare=_out_folder,  # the old main writes --carrier-best and --report-out into a folder it does not create
        old_dataset="toyctd",
    ),
    "check_stage1_argmax": Entry(
        "scripts.check_stage1_argmax",
        (
            "--data-dir",
            "{data}/toyctd/shards",
            "--actions-dir",
            "{data}/toyctd/_actions",
            "--home-teams",
            "{data}/toyctd/home_teams.json",
            "--store",
            "{data}/s1/s1.db",
            "--out",
            "{out}",
            "--k-neighbours",
            "2",
            "--objective-matches-per-provider",
            "3",
            "--allow-dirty",
        ),
        ("metrics.json", "carrier_selected.json"),
        ignore=("store",),  # the Stage-1 store's path (now its run's trials file)
        prepare=_stage1_store,
        old_dataset="_campaign",  # no staged dataset: the current main reads the folders named above
    ),
    "measure_covariate_invariance": Entry(
        "scripts.measure_covariate_invariance",
        ("--baseline-tree", "{data}/baseline", "--out", "{out}", "--allow-dirty"),
        ("metrics.json",),
        ignore=("baseline_commit",),  # the pipeline records the commit it checked out; the old main took a folder
        prepare=_pr5_baseline,
        old_dataset="_campaign",  # no dataset: committed fixtures and the baseline tree
        main_note=(
            "the entry point as this refit left it before its conversion: the main of made_from_tree plus the "
            "detection-mask change (`_observed_recipe`: every provider read as observed, main's rule, wherever an "
            "extractor takes the recipe)"
        ),
    ),
    "validate_team_kpi_reliability": Entry(
        "scripts.validate_team_kpi_reliability",
        ("--provider", "wyscout", "--wyscout-dir", "{data}/toywys", "--out", "{out}", "--allow-dirty"),
        ("metrics.json",),
        old_dataset="_campaign",  # no staged dataset: the current main reads the release files of --wyscout-dir
    ),
    "gk_observability_multi": Entry(
        "docs.research.gk-observability.gk_observability_multi",
        (),
        (
            "report.txt",
            "gk_observability_public.csv",
            "gk_observability_public_pergk.csv",
            "gk_observability_public_curve.csv",
        ),
        stdout="report.txt",
        ignore_lines=(r"^CSV:",),  # the path of the table the main wrote
        prepare=_fake_skillcorner_curl,
        collect=_research_csvs(
            "gk_observability_public.csv", "gk_observability_public_pergk.csv", "gk_observability_public_curve.csv"
        ),
        old_dataset="_campaign",  # no dataset: the main fetched the public matches from the pining API
        script=True,
        env=(("PATH", "{data}/bin:{PATH}"), ("PINING_FOR_THE_DATA_TOKEN", "toy-token")),
    ),
    "outfield_detection_probe": Entry(
        "docs.research.gk-observability.outfield_detection_probe",
        (),
        ("report.txt", "outfield_detection_public.csv"),
        stdout="report.txt",
        ignore_lines=(r"^CSV:",),  # the path of the table the main wrote
        prepare=_fake_skillcorner_curl,
        collect=_research_csvs("outfield_detection_public.csv"),
        old_dataset="_campaign",  # no dataset: the main fetched the public matches from the pining API
        script=True,
        env=(("PATH", "{data}/bin:{PATH}"),),
    ),
    "validate_gk_decision": Entry(
        "scripts.validate_gk_decision",
        ("--cache-dir", "{data}/gi_cache", "--out", "{out}", "--allow-dirty"),
        ("metrics.json",),
        prepare=_gi_manifest_and_cache,
        old_dataset="_campaign",  # no staged dataset: the main read the offline manifest and its GI cache
        script=True,
        env=(("SILLY_KICKS_PINING_MANIFEST_DIR", "{data}/manifest"),),
    ),
    "validate_shot_goalmouth_sb": Entry(
        "scripts.validate_shot_goalmouth_sb",
        ("--matches", "all", "--out", "{out}/shot_goalmouth_sb_report.json", "--allow-dirty"),
        ("shot_goalmouth_sb_report.json",),
        prepare=_pin_toy_statsbombpy,
        old_dataset="toygm",  # the fake pining serves the staged GS tracking corpus and its manifest
    ),
    "validate_das_native_parity": Entry(
        "scripts.validate_das_native_parity",
        ("--out", "{out}", "--allow-dirty"),
        ("metrics.json",),
        # what measures the machine: each leg's milliseconds per frame
        ignore=("timings_ms_per_frame",),
        old_dataset="toydas",  # the fake pining serves the staged tracking corpus
    ),
    "validate_coordination_numerics": Entry(
        "scripts.validate_coordination_numerics",
        (
            "--pass",
            "map",
            "--out",
            "{out}",
            "--providers",
            "skillcorner,gradientsports,idsse",
            "--in-package-params",
            "--allow-dirty",
        ),
        ("numerics_noflip.json",),
        # what measures the machine (the legs' wall clock), the tree's content hash, and the worker-combine population
        ignore=("stage_seconds", "run_tree_hash", "population"),
        old_dataset="toycoord",  # the fake pining serves the staged TF-58 corpus
        passes=(
            (
                "--pass",
                "reduce",
                "--out",
                "{out}",
                "--providers",
                "skillcorner,gradientsports,idsse",
                "--in-package-params",
                "--allow-dirty",
            ),
        ),
    ),
    "derive_coordination_params": Entry(
        "scripts.derive_coordination_params",
        ("--pass", "a", *_D1_ARGS),
        ("derivation.json", "_provider_params_generated.py"),
        # what measures the machine (each pass's seconds) and the worker-combine population
        ignore=("stage_seconds", "population"),
        old_dataset="toycoord",  # the fake pining serves the staged TF-58 corpus
        passes=tuple(("--pass", name, *_D1_ARGS) for name in ("b", "occlusion-cal", "occlusion", "reduce")),
        main_note=(
            "the main of made_from_tree with one constant changed, OCCLUSION_PROVIDERS = ('idsse',): the occlusion "
            "legs read only the fully observed providers (owner ruling 54; this refit made Gradient Sports "
            "detection-aware, so its occlusion rows no longer measure a fully observed match). And with the "
            "team_id and player_id of its pass shares made storable before the write, by the refit's own rule "
            "(_stages.storable_id_column): main's write refuses integer ids beside string ids, the mix the "
            "coordination toy holds since owner ruling 40 (owner ruling 63)"
        ),
    ),
    "calibrate_coordination": Entry(
        "scripts.calibrate_coordination",
        ("--layer", "a", "--level", "baseline", *_D2_ARGS),
        ("calibration.json", "_provider_params_generated.py"),
        # what measures the machine (each level's seconds), the worker-combine population, the store ids (digests
        # of the combine's shard generations, which the pipeline has not; it digests what the stores read), and the
        # list of unscoreable levels main did not write (owner ruling 57: main stopped at such a level; empty here)
        ignore=("stage_seconds", "population", "objective_ids", "unscoreable"),
        old_dataset="toycoord",  # the fake pining serves the staged TF-58 corpus
        passes=(
            *(("--layer", "a", "--level", level, *_D2_ARGS) for level in _D2_LEVELS),
            *(("--layer", layer, *_D2_ARGS) for layer in ("b", "joint", "confirm")),
        ),
        main_note=(
            "the main of made_from_tree with owner ruling 40's change: match_tables emits game_id, attacking_team_id "
            "and terminal_team_id as canonical strings (main's combine made the integer Gradient Sports values null "
            "beside the other providers' strings; main's own share write refuses that mix, so main runs on the "
            "mixed-id toy only with this change)"
        ),
    ),
    "validate_team_coordination": Entry(
        "scripts.validate_team_coordination",
        ("--pass", "metrics", *_TEAM_COORD_ARGS),
        ("metrics.json", "report.md"),
        # what measures the machine (the passes' timing), the tree's content hash, the worker-combine population, and
        # the stoppage leg's new population fields (owner ruling 31: which providers the agreement and spread cover)
        ignore=(
            "stage_timing",
            "run_tree_hash",
            "population",
            "agreement_scope",
            "n_matches_by_mode",
            "spread_population",
        ),
        ignore_lines=(r"^Provenance:",),  # the run's commit
        old_dataset="toycoord",  # the fake pining serves the staged TF-58 corpus
        passes=tuple(("--pass", name, *_TEAM_COORD_ARGS) for name in ("stoppage", "occlusion", "reduce")),
        main_note="SkillCorner + IDSSE: the current main fails on a Gradient Sports stoppage unit (owner ruling 31)",
    ),
    "validate_cover_shadow_rq1": Entry(
        "scripts.validate_cover_shadow_rq1",
        ("--pass-scores", "{data}/_campaign/rqps/pass_scores.parquet", "--out", "{out}", "--allow-dirty"),
        ("metrics.json", "README.md"),
        old_dataset="_campaign",  # no staged dataset: the current main reads the run's folder
    ),
    "validate_pass_risk_calibration": Entry(
        "scripts.validate_pass_risk_calibration",
        ("--pass-scores", "{data}/_campaign/rqps/pass_scores.parquet", "--out", "{out}", "--allow-dirty"),
        ("metrics.json", "README.md"),
        old_dataset="_campaign",
    ),
    "validate_receiver_widening": Entry(
        "scripts.validate_receiver_widening",
        ("--rows", "{data}/_campaign/toyrun/candidate_rows.parquet", "--out", "{out}", "--allow-dirty"),
        ("receiver_gate.json",),
        old_dataset="_campaign",  # no staged dataset: the fake pining source serves the toy's manifest order
        rtol=1e-9,
        rtol_cause=(
            "identification.max_rel_param_diff differs by 2 ulp between x86 and aarch64 (6.384685194054503 vs "
            "...501, relative 3e-16): ReceiverModel.fit is scikit-learn LogisticRegression with L-BFGS, an iterative "
            "solver over BLAS dot products and exp/log, whose last bits depend on the CPU type and the BLAS/libm "
            "build; every other value is bitwise equal. The gate's own criterion on the value is 1e-2."
        ),
    ),
    "regenerate_gs_et_native_gk": Entry(
        "scripts.regenerate_gs_et_native_gk",
        ("--cache-dir", "{data}/gs_cache", "--out-dir", "{out}"),
        ("frames.parquet", "meta.parquet"),
        prepare=_cache_without_extensions("toygsraw", "gs_cache"),
        main_note=(
            "the entry point as this refit left it before its conversion: the main of made_from_tree plus the GS "
            "detection change (each object's raw visibility and confidence flags ride along, through the loader's "
            "flattener)"
        ),
    ),
    # The four xT-GK entry points on the library xG (the library xG spec, section 5.6): each current main reads its
    # --cohort-cache files (the toy cohort runs plus the lakehouse-only columns); each pipeline reads the toy cohort
    # runs as declared campaign inputs. The keys and lines that the spec's output changes (owner ruling 16) change or
    # remove are left out of the compare: the v1 baseline, the reward provenance, ood_rate_by_source, authorising.
    "validate_xtgk_v2": Entry(
        "scripts.validate_xtgk_v2",
        ("--provider", "gradientsports", "--cohort-cache", "{data}/cache/cohort.parquet"),
        ("gradientsports.md", "stdout.txt"),
        stdout="stdout.txt",
        ignore_lines=_XTGK_V1_LINES,
        prepare=_xtgk_cache("gradientsports.md"),
        collect=_xtgk_report("gradientsports.md"),
        old_dataset="_campaign",
    ),
    "xtgk_v2_kappa_sweep": Entry(
        "scripts.xtgk_v2_kappa_sweep",
        ("--provider", "gradientsports", "--cohort-cache", "{data}/cache/cohort.parquet"),
        ("faithfulness_audit.md", "stdout.txt"),
        stdout="stdout.txt",
        ignore_lines=_XTGK_V1_LINES,
        prepare=_xtgk_cache("faithfulness_audit.md"),
        collect=_xtgk_report("faithfulness_audit.md"),
        old_dataset="_campaign",
    ),
    "xtgk_v2_keeper_discrimination": Entry(
        "scripts.xtgk_v2_keeper_discrimination",
        ("--provider", "gradientsports", "--cohort-cache", "{data}/cache/cohort.parquet"),
        ("keeper_discrimination.md", "stdout.txt"),
        stdout="stdout.txt",
        ignore_lines=_XTGK_V1_LINES,
        prepare=_xtgk_cache("keeper_discrimination.md"),
        collect=_xtgk_report("keeper_discrimination.md"),
        old_dataset="_campaign",
    ),
    "validate_xtgk_possession_value": Entry(
        "scripts.validate_xtgk_possession_value",
        ("--cohort-cache", "{data}/cache", "--out", "{out}/gate.json", "--allow-dirty"),
        ("gate.json",),
        ignore=("reward_provenance", "ood_rate_by_source", "authorising"),
        prepare=_xtgk_cache(gate=True),
        old_dataset="_campaign",
    ),
}
#: calibrate_coordination on the toy whose OAT moves two parameters, so the joint pass runs (owner ruling 47).
ENTRIES["calibrate_coordination_joint"] = dataclasses.replace(
    ENTRIES["calibrate_coordination"], toy="scripts.calibrate_coordination#joint"
)


def _source_sha256(module: str) -> str:
    """The sha256 of the module's source file, its line ends as LF: WHICH main made the golden."""
    import hashlib
    import importlib.util

    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ValueError(f"{module}: no source file")
    return hashlib.sha256(pathlib.Path(spec.origin).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@contextlib.contextmanager
def _in_dir(path: str | None):
    """Run the block in ``path`` (None: the current directory); the repository root stays importable."""
    if path is None:
        yield
        return
    import os

    repo = str(pathlib.Path(__file__).resolve().parents[2])
    saved, added = os.getcwd(), repo not in sys.path
    if added:
        sys.path.insert(0, repo)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(saved)
        if added:
            sys.path.remove(repo)


@contextlib.contextmanager
def _env(values: dict[str, str]):
    """Set ``values`` in the process environment for the block, and restore the old values after it."""
    import os

    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def toy_run(name: str, root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Entry ``name``'s pipeline run once on its toy under ``root``: ``(store, data root, out folder)``. The store and
    the data stay on disk, so a test can read the run again (`_stage_harness.recorded_context`)."""
    from scripts._toy_corpora import toy_session
    from tests.scripts._parity import run_serial

    e = ENTRIES[name]
    with toy_session(e.toy_key, root / "data") as (data, extra_env):
        run_serial(e.module, root / "store", data, list(e.new_argv), root / "out", env={**os.environ, **extra_env})
    return root / "store", data, root / "out"


def make(name: str) -> pathlib.Path:
    e = ENTRIES[name]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        data = tmp_path / "data"
        out = tmp_path / "out"
        # the toy and its environment (the open-data server of an open-data entry, the declared campaign inputs)
        from scripts._toy_corpora import toy_session

        with toy_session(e.toy_key, data) as (data, env), _env(env):
            if e.prepare is not None:
                e.prepare(data)
            entry_env = {k: v.format(data=data, PATH=os.environ.get("PATH", "")) for k, v in e.env}
            with _env(entry_env), _in_dir(e.cwd.format(data=data) if e.cwd else None):
                for argv in (e.old_argv, *e.passes):
                    if e.script:
                        _run_as_script(e, [a.format(out=out, data=data) for a in argv], data, out)
                    else:
                        H.run_current_main(
                            e.module, [a.format(out=out, data=data) for a in argv], data, e.old_dataset or e.dataset,
                            stdout=out / e.stdout if e.stdout else None,
                        )  # fmt: skip
            if e.collect is not None:
                e.collect(out)
        record = {"entry_point": e.module, "argv": list(e.old_argv), "fixture": name}
        if e.passes:
            record["passes"] = [list(a) for a in e.passes]
        record["entry_point_sha256"] = _source_sha256(e.module)
        if e.main_note:
            record["main_note"] = e.main_note
        return H.write_golden(
            name,
            out,
            e.files,
            record,
            alias=dict(e.alias),
            pipeline_names=dict(e.pipeline_names),
        )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(make(n))
