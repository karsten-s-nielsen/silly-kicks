"""The research re-run drivers take the refit models as a declared input (refit 4.144.0; spec 12 step 8).

A re-run reads the models the release campaign refits, never the bundled ones:
  - locally and on the DGX, ``--models <dir>``: one subfolder per model, named by its manifest wheel artifact id
    (``<dir>/ghost_default/``, ``<dir>/xshot_default/``, ...), each holding that model's bundle files;
  - on HF, ``--models-from '<json>'``: a model name -> the declared path prefix (``<run_key>/<path>``) of its files; the
    files are the job's ``[[jobs.campaign_inputs]]``, each read whole with its sha256 checked
    (`scripts._driver_sources.read_campaign_artifact`) into a local folder.
``--research-rerun`` makes the models required: without them the run refuses, so a re-run never reads a bundled model
by accident. Without the flag a driver runs as before (a model it is not given is its bundled one).

Each model file's sha256 keys the stage token (`models_token`) and goes into the output's provenance
(`model_provenance`, through `scripts._input_contract.declare_inputs`); `scripts.hf_jobs.check_research_models` then
proves that the adopted tree holds those exact files.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from scripts._stages import Param

#: Where declared model files are copied on a job (the system temp folder, outside the checkout).
_LOCAL_ROOT = Path(tempfile.gettempdir()) / "research-models"


def models_params(
    models_help: str = "dir of the refit models: one subfolder per model name (a re-run)",
) -> tuple[Param, ...]:
    """The three parameters a re-run driver adds to its pipeline (``models_help``: a driver with its own layout)."""
    return (
        Param("models", str, None, help=models_help),
        Param("models_from", str, None, help="JSON: model name -> the declared campaign-input prefix of its files"),
        Param("research_rerun", bool, False, flag=True, help="a re-run: the models are required (never the bundled)"),
    )


def _adopted_dirs() -> dict[str, str]:
    """``{wheel artifact id: its repository path}``: where each model is adopted (`docs/artifacts/manifest.toml`)."""
    from scripts.hf_jobs import manifest as mf

    return {a.id: a.path for a in mf.load().artifacts.values() if a.kind == "wheel"}


def model_dirs(
    params: Mapping, names: Sequence[str], *, layout: Mapping[str, str] | None = None
) -> dict[str, Path | None]:
    """``{name: the folder of that model's files}``; ``None`` = the bundled model (only outside a re-run). A name is a
    manifest wheel artifact id (one source for where the model is adopted). ``layout`` maps a name to its subfolder of
    ``--models`` when a driver reads a job's output folder there (default: the name)."""
    unknown = sorted(set(names) - set(_adopted_dirs()))
    if unknown:
        raise SystemExit(f"{unknown}: not a wheel artifact of the manifest (docs/artifacts/manifest.toml)")
    if params.get("models"):
        root = Path(params["models"])
        sub = {n: (layout or {}).get(n, n) for n in names}
        missing = [sub[n] for n in names if not (root / sub[n]).is_dir()]
        if missing:
            raise SystemExit(f"--models {root}: no subfolder {missing} (one per model)")
        return {n: root / sub[n] for n in names}
    if params.get("models_from"):
        return {n: _materialize(n, json.loads(params["models_from"])) for n in names}
    if params.get("research_rerun"):
        raise SystemExit(
            f"a research re-run reads the refit models {list(names)}: pass --models <dir> or --models-from (HF); "
            "it never reads the bundled ones"
        )
    return {n: None for n in names}


def _materialize(name: str, prefixes: Mapping[str, str]) -> Path:
    """The declared campaign inputs under ``name``'s prefix, read whole (sha256 checked) into a local folder."""
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    if name not in prefixes:
        raise SystemExit(f"--models-from names no prefix for the model {name!r}")
    prefix = prefixes[name].rstrip("/") + "/"
    files = [d for d in declared_campaign_inputs() if f"{d['run_key']}/{d['path']}".startswith(prefix)]
    if not files:
        raise SystemExit(f"the job declares no campaign input under {prefix} (the model {name!r})")
    dest = _LOCAL_ROOT / name
    dest.mkdir(parents=True, exist_ok=True)
    for d in files:
        local = read_campaign_artifact(d["run_key"], d["path"], sha256=d["sha256"])
        (dest / PurePosixPath(d["path"]).name).write_bytes(local.read_bytes())
    return dest


def model_provenance(dirs: Mapping[str, Path | None]) -> list[dict]:
    """Each model file's name, sha256 and adopted path, sorted (the output's provenance and the input contract); a
    bundled model is recorded as such."""
    adopted = _adopted_dirs()
    out: list[dict] = []
    for name in sorted(dirs):
        d = dirs[name]
        if d is None:
            out.append({"model": name, "file": None, "sha256": "bundled"})
            continue
        for f in sorted((p for p in d.iterdir() if p.is_file()), key=lambda p: p.name):  # one order on every OS
            out.append(
                {
                    "model": name,
                    "file": f.name,
                    "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                    "adopted_path": f"{adopted[name]}/{f.name}",
                }
            )
    return out


def models_token(params: Mapping, names: Sequence[str], *, layout: Mapping[str, str] | None = None) -> dict[str, str]:
    """``{name: one sha256 over its files}`` (or ``"bundled"``) for a stage's declared constants: a changed model
    file is a new token."""
    if not (params.get("models") or params.get("models_from")) and not params.get("research_rerun"):
        return {n: "bundled" for n in names}
    token: dict[str, str] = {}
    for rec_name, recs in _by_model(model_provenance(model_dirs(params, names, layout=layout))).items():
        token[rec_name] = hashlib.sha256(json.dumps(recs, sort_keys=True).encode("utf-8")).hexdigest()
    return token


def _by_model(prov: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for rec in prov:
        out.setdefault(rec["model"], []).append(rec)
    return out


def load_model(dirs: Mapping[str, Path | None], name: str, cls, variant: str):
    """The model ``name``: ``cls.load(<its folder>)`` when the run names one, else the bundled
    ``cls.from_variant(variant)`` (only outside a re-run; `model_dirs` refuses a re-run without its models)."""
    d = dirs[name]
    return cls.load(d) if d is not None else cls.from_variant(variant)


def models_contract(driver: str, dirs: Mapping[str, Path | None]) -> dict | None:
    """The input contract a re-run writes into its output (each model file and its sha256), or ``None`` when every
    model is the bundled one (the output then stays as it was)."""
    if all(d is None for d in dirs.values()):
        return None
    from scripts._input_contract import declare_inputs

    return declare_inputs(driver=driver, models=model_provenance(dirs))
