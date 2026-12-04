"""Persist the trial-invariant F1b study inputs so studies can run as parallel workers (spec 6, 5c).

The ~15 nested-HPO studies (3 candidates x k folds) all consume the same ``(X, y, groups)`` plus the
same ``providers`` / ``match_ids`` / ``is_public`` that build the candidate masks and the public-fold
split. This module writes those once into a shard root and reads them back, so:

- a worker (`run_one_study`) reconstructs exactly the rows a serial ``_paired_data_effect`` would feed
  its ``_hpo_once`` for one ``(candidate, fold)``, and
- the reduce (`assemble_studies`) rebuilds the identical masks + folds to run the cheap paired deltas,
  ship decision, and final fit over the cached study params.

``X`` rides the zero-copy corpus mmap (``_corpus_mmap``); the small arrays and the scalar config are
plain ``.npy`` / JSON. Everything is pickle-free (house style): object arrays become fixed-width
unicode, which ``np.save`` writes without pickle.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._corpus_mmap import load_design_matrix, persist_design_matrix
from silly_kicks.tracking import TwoArmTraining


@dataclass
class StudyInputs:
    X: pd.DataFrame  # mmap-backed when uniform dtype
    y: np.ndarray
    groups: np.ndarray
    providers: np.ndarray
    match_ids: np.ndarray
    is_public: np.ndarray
    config: dict
    #: ADR-123 Amendment B: candidate-arm row masks {name -> bool mask}, supplied via the --arms job
    #: parameter and persisted so fan-out study workers rebuild byte-identical masks with NO provider
    #: logic. Empty for a pre-Amendment-B inputs dir (back-compat).
    arms: dict[str, np.ndarray] = field(default_factory=dict)


_CONFIG = "study_config.json"

#: The tag suffix of a nested gate-fold study (ADR-131): ``{arm}_gf{k}`` tunes on the arm's rows outside gate fold k.
#: It never collides with the paired path's ``{name}_f{fold}`` tags, which use the public folds.
GATE_FOLD_SEP = "_gf"


def study_tags(arm_names, n_public_folds: int, cv_arms: dict[str, int], *, run_paired: bool) -> list[str]:
    """The ``study`` stage's tags: today's set (the paired ``{name}_f{fold}`` studies and the full-rows studies, or
    ``single``), then one nested gate-fold study per cv arm and gate fold (ADR-131), in sorted-arm, fold order.

    An arm name that contains ``_gf`` is refused: ``x_gf1`` would collide with arm ``x``'s gate-fold study tag, and
    `gate_fold_rows` would resolve it to arm ``x``'s rows."""
    clash = sorted(n for n in [*arm_names, *cv_arms] if GATE_FOLD_SEP in n)
    if clash:
        raise ValueError(f"arm names must not contain {GATE_FOLD_SEP!r} (the gate-fold study suffix): {clash}")
    if run_paired:
        names = sorted(arm_names)
        tags = [f"{name}_f{fold}" for fold in range(n_public_folds) for name in names] + names
    else:
        tags = ["single"]
    return tags + [f"{arm}{GATE_FOLD_SEP}{k}" for arm in sorted(cv_arms) for k in range(int(cv_arms[arm]))]


def gate_fold_rows(tag: str, arm_rows, plan, y: np.ndarray, groups: np.ndarray) -> np.ndarray | None:
    """The rows a nested gate-fold study ``{arm}_gf{k}`` tunes on: the arm's rows (``arm_rows(arm)``, ascending)
    outside gate fold ``k`` of the trainer's gate fold ``plan(y, groups)``, ascending. ``None`` if ``tag`` is not a
    gate-fold tag. An unknown arm raises (from ``arm_rows``)."""
    name, sep, k = tag.rpartition(GATE_FOLD_SEP)
    if not (sep and name and k.isdigit()):
        return None
    rows = arm_rows(name)
    _i, tr, _te = plan(y[rows], groups[rows])[int(k)]
    return rows[np.sort(tr)]


class TrialPrinter:
    """The ``OptunaStrategy.run(observer=...)`` sink of a study (HFU spec 14.8): one line per finished trial,
    ``[progress] study <tag> trial <k>/<n> best=<v> in <s> s``. ruthless documents the observer as a neutral
    sink that never changes the search. ``k`` counts THIS call's trials (a resumed study continues its global
    trial numbers); ``best`` is the lowest ``metric`` of this call (the xshot/xcross studies minimise it)."""

    def __init__(self, tag: str, n_trials: int, *, metric: str) -> None:
        self.tag, self.n_trials, self.metric = tag, n_trials, metric
        self.k, self.best, self.t0 = 0, math.inf, time.monotonic()

    def __call__(self, event) -> None:
        self._record(float(event.metrics[self.metric]))

    def optuna_callback(self, study, trial) -> None:
        """The same line from an ``optuna`` ``study.optimize(callbacks=[...])`` hook (the xsuccess HPO, launch-4
        finding F21). optuna calls it after each finished trial; it reads the trial and never changes the
        sampler. A failed trial has no value: it is counted and leaves ``best`` unchanged."""
        self._record(None if trial.value is None else float(trial.value))

    def _record(self, value: float | None) -> None:
        self.k += 1
        if value is not None:
            self.best = min(self.best, value)
        s = time.monotonic() - self.t0
        line = f"[progress] study {self.tag} trial {self.k}/{self.n_trials} best={self.best:.6g} in {s:.1f} s"
        print(line, file=sys.stderr, flush=True)


def print_fold(trainer: str, k: int, n: int, t0: float) -> None:
    """``[progress] <trainer> fold <k>/<n> in <s> s`` after a CV fold (HFU spec 15.3); ``t0`` is the loop start."""
    print(f"[progress] {trainer} fold {k}/{n} in {time.monotonic() - t0:.1f} s", file=sys.stderr, flush=True)


def _save_str_array(path: Path, arr) -> None:
    a = np.asarray(arr)
    np.save(path, a.astype(str) if a.dtype == object else a)


def persist_study_inputs(
    shard_root: str | Path,
    *,
    X,
    y,
    groups,
    providers,
    match_ids,
    is_public,
    config: dict,
    arms: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write ``(X, y, groups, providers, match_ids, is_public)`` + ``config`` under ``shard_root``.

    ``arms`` (ADR-123 Amendment B) are the candidate-arm row masks; each is written to
    ``arms/<name>.npy`` so fan-out study workers rebuild byte-identical masks from the parameter.
    """
    root = Path(shard_root)
    root.mkdir(parents=True, exist_ok=True)
    persist_design_matrix(X, y, groups, root / "corpus")
    _save_str_array(root / "providers.npy", providers)
    _save_str_array(root / "match_ids.npy", match_ids)
    np.save(root / "is_public.npy", np.asarray(is_public, dtype=bool))
    if arms:
        arms_dir = root / "arms"
        arms_dir.mkdir(exist_ok=True)
        for name, mask in arms.items():
            np.save(arms_dir / f"{name}.npy", np.asarray(mask, dtype=bool))
    (root / _CONFIG).write_text(json.dumps(config), encoding="utf-8")
    return root


def _study_shard_path(study_shard_dir: str | Path, tag: str) -> Path:
    return Path(study_shard_dir) / f"{tag}.study.json"


def read_study_shard(study_shard_dir: str | Path, tag: str, *, objective_id: str, n_trials: int) -> dict | None:
    """The cached frozen params for study ``tag`` -- or None when there is no shard to TRUST.

    A shard is the result of one HPO store, so it is reused under exactly the store's resume rule (D21):
    only when it was written under the same ``objective_id`` (objective class + commit + declared inputs
    + per-fold tag; a dirty tree's id carries a per-call nonce, so it never matches) and the same
    ``n_trials`` (a larger budget resumes the store and can move the best params). Anything else -- a
    shard from another run's code / corpus / trial budget, or an identity-less one -- is recomputed,
    never served stale.
    """
    shard = _study_shard_path(study_shard_dir, tag)
    if not shard.exists():
        return None
    cached = json.loads(shard.read_text(encoding="utf-8"))
    if cached.get("objective_id") != objective_id or cached.get("n_trials") != n_trials:
        return None
    return dict(cached["params"])


def write_study_shard(study_shard_dir: str | Path, tag: str, params: dict, *, objective_id: str, n_trials: int) -> Path:
    """Write study ``tag``'s frozen params with the identity :func:`read_study_shard` checks."""
    shard = _study_shard_path(study_shard_dir, tag)
    shard.parent.mkdir(parents=True, exist_ok=True)
    payload = {"tag": tag, "objective_id": objective_id, "n_trials": n_trials, "params": params}
    shard.write_text(json.dumps(payload), encoding="utf-8")
    return shard


def load_study_inputs(shard_root: str | Path) -> StudyInputs:
    """Reconstruct the study inputs written by :func:`persist_study_inputs`."""
    root = Path(shard_root)
    X, y, groups = load_design_matrix(root / "corpus")
    arms_dir = root / "arms"
    arms = {p.stem: np.load(p, allow_pickle=False) for p in sorted(arms_dir.glob("*.npy"))} if arms_dir.exists() else {}
    return StudyInputs(
        X=X,
        y=y,
        groups=groups,
        providers=np.load(root / "providers.npy", allow_pickle=False),
        match_ids=np.load(root / "match_ids.npy", allow_pickle=False),
        is_public=np.load(root / "is_public.npy", allow_pickle=False),
        config=json.loads((root / _CONFIG).read_text(encoding="utf-8")),
        arms=arms,
    )


#: The stoppage side columns, the stoppage record and the pooled skill live on the library's `TwoArmTraining`;
#: these names stay bound here for the trainers and their tests.
STOPPAGE_SIDE_PREFIX = TwoArmTraining.stoppage_side_prefix
stoppage_side_columns = TwoArmTraining.stoppage_side_columns
stoppage_block = TwoArmTraining.stoppage_block
cv_skill = TwoArmTraining.cv_skill


# --- The cv stage's nested gate (ADR-131): fold-unit payloads and the pooled skill --------------------------------


def gate_fold_params(ctx, arm: str, k: int) -> dict:
    """The params of gate fold ``k`` of ``arm``: its nested study ``{arm}_gf{k}`` (ADR-131)."""
    return ctx.upstream("study")[f"{arm}{GATE_FOLD_SEP}{k}"]["params"]


#: The per-model size gate ``artifact_size_lt_5mb`` on the xShot/xCross bundles (ADR-132; corpus widening spec 5.6;
#: the value TF-16 pre-registered for these boosters). A bundle of this many bytes or more fails closed.
ARTIFACT_SIZE_LIMIT_BYTES = 5_000_000


def artifact_size_gate(files) -> tuple[int, bool]:
    """``(total bytes, artifact_size_lt_5mb)`` of a bundle FileSet's files (the ``artifact_size_bytes`` total)."""
    n = sum(len(b) for b in files.values())
    return n, n < ARTIFACT_SIZE_LIMIT_BYTES


def _npy(arr: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _from_npy(data: bytes) -> np.ndarray:
    import io

    return np.load(io.BytesIO(data), allow_pickle=False)


def cv_unit(out, positive_rate: float, tr, te, y, groups, providers) -> dict:
    """One cv fold unit's payload. ``out`` is the fold function's ``return_oof=True`` result ``(metrics_tuple, p,
    train_rate)``, or None for a skipped fold (no rows). ``tr`` / ``te`` are the training / held-out positions within
    the arm's rows; ``y``, ``groups`` and ``providers`` are the arm's labels, match labels and row-aligned providers.

    ADR-132 (corpus widening spec 5.7): the unit also carries the held-out rows' provider IDENTITIES (``sportec`` ->
    ``idsse``) and each provider's training-fold true rate from ``tr`` (the rows behind ``train_rate``; NaN for a
    held-out provider with no training rows). An empty provider refuses the unit. ``providers=None`` (an in-process
    composition without providers) records none, so ``cv_skill`` emits no ``by_provider`` and the per-provider gates
    fail closed."""
    if out is None:
        return {
            "fold": None,
            "positive_rate": positive_rate,
            "train_rate": None,
            "train_rate_by_provider": {},
            "te": np.zeros(0, dtype=np.int64),
            "p": np.zeros(0, dtype=np.float64),
            "y": np.zeros(0, dtype=np.int8),
            "groups": np.zeros(0, dtype="<U1"),
            "providers": np.zeros(0, dtype="<U1"),
        }
    res, p, train_rate = out
    te = np.asarray(te, dtype=np.int64)
    unit = {
        "fold": list(res),
        "positive_rate": positive_rate,
        "train_rate": train_rate,
        "te": te,
        "p": np.asarray(p, dtype=np.float64),
        "y": np.asarray(y)[te].astype(np.int8),
        "groups": np.asarray(groups)[te].astype(str),
    }
    if providers is not None:
        from scripts._corpus_identity import provider_identity

        ident = np.array([provider_identity(v) for v in np.asarray(providers).tolist()], dtype=str)
        tr = np.asarray(tr, dtype=np.int64)
        y_tr, id_tr = np.asarray(y)[tr], ident[tr]
        rates = {}
        for prov in sorted(set(id_tr.tolist()) | set(ident[te].tolist())):
            sel = id_tr == prov
            rates[prov] = float(y_tr[sel].mean()) if sel.any() else float("nan")
        unit["train_rate_by_provider"] = rates
        unit["providers"] = ident[te]
    return unit


def cv_unit_fileset(unit: dict):
    """The unit as a FileSet: ``fold.json`` (the metrics tuple, the arm's rate, the training rate) and the held-out
    arrays ``te.npy``, ``p.npy``, ``y.npy``, ``groups.npy`` (pickle-free)."""
    from scripts._stages import FileSet

    head = {k: unit[k] for k in ("fold", "positive_rate", "train_rate", "train_rate_by_provider") if k in unit}
    files = {"fold.json": json.dumps(head, allow_nan=True).encode("utf-8")}
    files.update({f"{k}.npy": _npy(unit[k]) for k in ("te", "p", "y", "groups", "providers") if k in unit})
    return FileSet(files)


def read_cv_unit(fs) -> dict:
    """The inverse of `cv_unit_fileset`."""
    unit = json.loads(fs.files["fold.json"])
    arrays = ("te", "p", "y", "groups", "providers")
    unit.update({k: _from_npy(fs.files[f"{k}.npy"]) for k in arrays if f"{k}.npy" in fs.files})
    return unit


#: The out-of-fold table a staged xShot / xCross fit writes beside its bundle (refit 4.144.0; spec 5.10): the
#: input of gate B and of the attribution run. It stays in the run's staging folder: `adopt` bundles only the
#: allowlisted files.
OOF_FILE = "cv_oof.parquet"


def _match_digest(value: object) -> str:
    """A stable digest of a match label (in-job outputs carry digests, never the raw corpus id)."""
    import hashlib

    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def oof_from_units(units: Mapping[str, Mapping], *, groups, providers, arm_rows) -> pd.DataFrame:
    """The out-of-fold table from the cv units ``{"<arm>__<fold>": unit}``: one row per held-out row with its arm,
    fold, match digest, ordinal within its match (in extract order), provider, label ``y`` and prediction ``p``.

    ``groups`` / ``providers`` are the extract rows' match labels and providers; ``arm_rows(arm)`` maps an arm to
    its rows' positions in the extract (a unit's ``te`` indexes the arm's rows). The (match, ordinal) key is the
    same for two fits of one staged corpus -- the G fit and its control read the same rows in the same order."""
    groups = np.asarray(groups).astype(str)
    ordinal = pd.Series(np.arange(len(groups))).groupby(groups).cumcount().to_numpy()
    parts = []
    for key in sorted(units):
        arm, _, fold = key.rpartition("__")
        unit = units[key]
        rows = np.asarray(arm_rows(arm))[np.asarray(unit["te"], dtype=np.int64)]
        parts.append(
            pd.DataFrame(
                {
                    "arm": arm,
                    "fold": int(fold),
                    "match": [_match_digest(g) for g in groups[rows]],
                    "row": ordinal[rows].astype(np.int64),
                    "provider": np.asarray(providers)[rows].astype(str),
                    "y": np.asarray(unit["y"]).astype(np.int8),
                    "p": np.asarray(unit["p"], dtype=np.float64),
                }
            )
        )
    cols = ["arm", "fold", "match", "row", "provider", "y", "p"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def oof_file(ctx, *, keys, groups, providers, arm_rows) -> bytes:
    """The ``cv`` stage's units ``keys`` (the trainer's own ``_cv_units``) read back from the store (one listing) as
    the :data:`OOF_FILE` parquet bytes."""
    import io

    from scripts._stages import read_listed

    gen = ctx.generation("cv")
    names = ctx.store.names(gen)
    units = {k: read_cv_unit(read_listed(ctx.store, gen, k, names)) for k in sorted(keys)}
    buf = io.BytesIO()
    oof_from_units(units, groups=groups, providers=providers, arm_rows=arm_rows).to_parquet(buf, index=False)
    return buf.getvalue()
