"""Native-DAS corpus parity + performance driver (owner-run, DGX; ADR-107/108, spec 7.2).

Runs FOUR legs over the owner-tier pining corpus and writes an AGGREGATES-ONLY artifact
(``docs/research/das_native_parity/metrics.json``) -- never owner-tier rows (ADR-038):

* ``reference``  -- ``accessible-space`` 2.0.15, per ``(game, period)``, on float64 inputs, with the
  native direction supplied through ``attacking_direction_col`` (the golden-generator recipe). Imported
  LAZILY (the ``das-reference`` dev extra); never installed in CI. Stubbed by the golden reference
  outputs in the driver's local reduce-path test, so the full map+reduce runs offline.
* ``native numpy (reference quadrature)`` -- the parity target versus the library (delta ~ 1e-12).
* ``native numba (reference quadrature)`` -- engine-vs-engine (delta ~ 1e-10; ADR-076 precedent).
* ``native production (periodic quadrature)`` -- the shipped engine; its difference from the reference
  leg is the quadrature shift the ADR/CHANGELOG quote (ADR-108).

An ADR-128 pipeline (refit 4.144.0, the HF move; owner ruling 26): the ``reference_env`` stage probes the
reference interpreter once (``--reference-python``, else ``$SK_DAS_REFERENCE_PYTHON``: the job image's
``/opt/das-ref``), the ``parity`` stage scores one staged match per unit (a failed match fails the stage: no report
over a partial corpus), and the ``report`` stage computes the parity percentiles as CORPUS statistics over every
unit. ``--benchmark`` runs the ``benchmark`` stage instead (the path-timing leg under the old-path interpreter).
The legs ``_das_reference_leg.py`` and ``_das_path_timing.py`` run as subprocesses of these stages. The input
contract declares which symbols the numbers depend on (ADR-056).

The commit-2 artifact GATE (``tests/tracking/test_das_parity_artifact.py``) checks the spec 4.2 / 7.2
bounds against the owner run; this driver's own test pins the reduce PATH + schema + conservation.

Usage:
    python -m scripts.validate_das_native_parity --run-all --out docs/research/das_native_parity
    python -m scripts.validate_das_native_parity --run-all --out <dir> --benchmark \
        --benchmark-sample-json <sample.json>
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypeVar, cast

import numpy as np
import pandas as pd

from scripts._das_reference_leg import _check_reference_env, _id_key
from scripts._input_contract import declare_inputs
from scripts._parquet_bytes import read_parquet_file
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.id_compat import canonical_id
from silly_kicks.tracking._das_pack import PackedFrames, Reason
from silly_kicks.tracking._das_params import DAS_PARAMS
from silly_kicks.tracking._gk_resolve import resolve_defended_goals

_FRAME_KEYS = ("game_id", "period_id", "frame_id")
_X_OFFSET = 52.5

#: The velocity-bearing tracking providers scored by default (spec 7.2). ``statsbomb`` is NOT here: its
#: SB360 freeze-frames are velocity-less (ADR-063) and structurally unscoreable, recorded in the
#: population block. The owner overrides with ``--providers`` for a subset or to add statsbomb.
_DEFAULT_PROVIDERS = ("skillcorner", "gradientsports", "idsse")

#: The reference quadrature profile (parity-only; the shipped default is periodic, ADR-108).
_REFERENCE_PARAMS = dataclasses.replace(DAS_PARAMS, quadrature="reference")

#: The direction column the driver writes onto the frames before every leg, so all four legs score the
#: SAME per-frame direction (spec 7.2 "same direction"). Never a caller-facing name.
_DIR_COL = "_das_parity_dir"

#: numba thread counts profiled for the ms/frame table (spec 7.2). Only the ones <= os.cpu_count() run.
_THREAD_SWEEP = (1, 2, 4, 8, 16, 20)

#: das-native spec 4.1 golden-fixture bounds, applied PER ROW on the corpus (np.allclose, rtol = atol).
_GOLDEN_TOL_NUMPY = 1e-12
_GOLDEN_TOL_NUMBA = 1e-10

#: Pack reason -> shard column, so the reduce reports each divergence / degrade class (spec 7.2).
_REASON_COLS = {
    0: "reason_ok",
    1: "reason_no_possession",
    2: "reason_no_ball",
    3: "reason_no_players",
    4: "reason_ball_nan",
    5: "reason_poss_team_absent",
    6: "reason_direction_unresolved",
}

_SHARD_SCHEMA_VERSION = "das-native-parity-4"
_EMITTED_SHARD_COLUMNS = [
    "grain",  # "team" (per scored frame) | "player" (per player per frame) | "match" (per-match scalars)
    "provider",
    "game_id",
    "period_id",
    "frame_id",
    "player_id",
    # --- team/player rows: reference (accessible-space) vs native numpy, both in reference quadrature ---
    "abs_das",
    "rel_das",
    "abs_as",
    "rel_as",
    "finite_ref",
    "finite_native",
    "quad_shift_das",  # native periodic - native reference (the ADR-108 shift)
    "numba_minus_numpy_das",  # native numba - native numpy (reference quad); NaN when numba absent
    "numba_minus_numpy_as",  # the same for AS (team + player rows): all four numba cells are measured
    # The frame's Reason code, so the reduce can grade / finite-mask over reason==OK rows only (a non-OK
    # frame yields native NaN vs a fictional reference value). Present on team/player rows; OK on match
    # rows. The per-class NaN-degrade accounting is the match rows' reason_counts (D-BALLNAN, ...).
    "reason",
    # --- match rows: per-match scalars (NaN on team/player rows) ---
    "n_scored_frames",
    "ms_frame_ref",
    "ms_frame_numpy",
    "ms_frame_numba",
    "ms_frame_periodic",
    "n_dkey_frames",  # frames whose (game, frame_id) recurs in another period (the D-KEY figure)
    "n_dir_compared",  # frames compared against the library's OWN direction inference
    "n_dir_disagree",  # ... of which the team DAS disagrees
    *(_REASON_COLS[k] for k in sorted(_REASON_COLS)),
]


def input_contract() -> dict:
    """Declare WHICH SYMBOLS these numbers depend on (ADR-056)."""
    return declare_inputs(
        driver="validate_das_native_parity",
        params={
            "das_params": dataclasses.asdict(DAS_PARAMS),
            "reference_quadrature": _REFERENCE_PARAMS.quadrature,
            "reference_env_pins": {"accessible-space": "2.0.15", "pandas": "<3"},
            "thread_sweep": list(_THREAD_SWEEP),
            "schema": _SHARD_SCHEMA_VERSION,
            "golden_tolerances": {"numpy": _GOLDEN_TOL_NUMPY, "numba": _GOLDEN_TOL_NUMBA},
        },
        extractors=["silly_kicks.tracking._das_pack", "silly_kicks.tracking._das_engine"],
        models=["silly_kicks.tracking._das_params"],
    )


# --------------------------------------------------------------------------------------------------
# Legs.
# --------------------------------------------------------------------------------------------------


def _direction_column(frames: pd.DataFrame, *, direction_col: str | None) -> pd.DataFrame:
    """Return ``frames`` carrying :data:`_DIR_COL` -- the per-frame +1/-1/NaN direction all legs share.

    Production: build the ``GoalMap`` from the FULL frames (ADR-055, ``resolve_defended_goals``) and
    derive the sign from the possession team's attacked goal. The test injects golden frames that
    already carry a ``dir`` column and passes ``direction_col="dir"`` (those frames have no keeper rows,
    so the GoalMap path is exercised by ``test_das_pack`` / ``test_das_divergences`` D-DIR instead).
    """
    out = frames.copy()
    if direction_col is not None:
        out[_DIR_COL] = pd.to_numeric(out[direction_col], errors="coerce").astype("float64")
        return out

    gm = resolve_defended_goals(frames)
    poss_by_frame = frames.groupby(list(_FRAME_KEYS), observed=True)["team_in_possession"].agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else None
    )
    dir_by_key: dict[tuple, float] = {}
    for key, poss in poss_by_frame.items():
        k = cast(tuple, key)  # a 3-key groupby always yields a 3-tuple index
        if poss is None or pd.isna(poss):
            dir_by_key[k] = np.nan
            continue
        attacked = gm.attacked_goal(k[0], k[1], poss, allow_guess=True)
        dir_by_key[k] = np.nan if attacked is None else (1.0 if attacked >= _X_OFFSET else -1.0)
    keys = list(zip(*(out[c] for c in _FRAME_KEYS), strict=True))
    out[_DIR_COL] = [dir_by_key.get(tuple(k), np.nan) for k in keys]
    return out


def _native_player_key(v) -> int | str:
    """The native leg's player join key: the reference leg's own rule (``_id_key``) over ``canonical_id``.

    Integral ids (SkillCorner, GS) key as ints, as before; string ids (IDSSE ``DFL-OBJ-*``) key as the
    string. Player rows never carry an NA id.
    """
    return _id_key(str(canonical_id(v)))


def _run_native(
    frames: pd.DataFrame, params, *, engine: Literal["auto", "numpy", "numba"]
) -> tuple[pd.DataFrame, pd.DataFrame, PackedFrames]:
    """Pack ``frames`` (direction from :data:`_DIR_COL`), run ``compute_das``, return tidy team/player
    frames sorted by key plus the ``PackedFrames`` (the reduce reads its per-frame reason + defender
    geometry to tag divergences) -- the driver's own copy of the test helper (scripts must not import
    tests)."""
    from silly_kicks.tracking._das_engine import compute_das
    from silly_kicks.tracking._das_pack import pack_frames

    packed = pack_frames(frames, attacking_direction_col=_DIR_COL)
    res = compute_das(packed, params, engine=engine)
    keys = packed.keys
    team = (
        pd.DataFrame(
            {
                "game_id": keys["game_id"].to_numpy(),
                "period_id": keys["period_id"].to_numpy(),
                "frame_id": keys["frame_id"].to_numpy(),
                "team_as": res.team_as,
                "team_das": res.team_das,
            }
        )
        .sort_values(list(_FRAME_KEYS), kind="stable")
        .reset_index(drop=True)
    )
    counts = np.diff(packed.offsets)
    rep = keys.loc[keys.index.repeat(counts)].reset_index(drop=True)
    pids = frames["player_id"].to_numpy()[packed.p_input_pos]
    player = (
        pd.DataFrame(
            {
                "game_id": rep["game_id"].to_numpy(),
                "period_id": rep["period_id"].to_numpy(),
                "frame_id": rep["frame_id"].to_numpy(),
                "player_id": [_native_player_key(v) for v in pids],
                "player_as": res.player_as,
                "player_das": res.player_das,
            }
        )
        .sort_values([*_FRAME_KEYS, "player_id"], kind="stable")
        .reset_index(drop=True)
    )
    return team, player, packed


def _frame_flags(packed: PackedFrames) -> pd.DataFrame:
    """One row per scored frame: ``(game_id, period_id, frame_id, reason)`` for the reduce.

    Keys carry the native dtypes (from ``packed.keys``) so the left-merge onto the parity rows aligns.
    The ``reason`` lets the reduce grade / finite-mask over the scoreable (``reason == OK``) rows only.
    """
    keys = packed.keys.reset_index(drop=True)
    return pd.DataFrame(
        {
            "game_id": keys["game_id"].to_numpy(),
            "period_id": keys["period_id"].to_numpy(),
            "frame_id": keys["frame_id"].to_numpy(),
            "reason": packed.reason.astype(np.uint8),
        }
    )


# The reference DAS leg runs ``accessible-space`` 2.0.15 in a PINNED PANDAS-2 SUBPROCESS: the library is
# silently broken under the driver's pandas 3 (Copy-on-Write makes its internal ``PLAYER_POS`` read-only,
# so its offside step raises a ``ValueError`` it catches and skips -- see scripts/_das_reference_leg.py
# and ADR-107/108). The recipe (``_REFERENCE_COMMON`` / ``_reference_lib_frames``) and the fail-loud env
# guard live in that sk-free module; the gate that pins the recipe to the golden generator's ``_COMMON``
# is tests/scripts/test_das_reference_leg.py.
_REFERENCE_MODULE = Path(__file__).with_name("_das_reference_leg.py")
_PROVISION_HINT = (
    "the job image's /opt/das-ref venv (docker/jobs.Dockerfile: 'accessible-space==2.0.15', pandas<3 and pyarrow, "
    "pinned by hash)"
)
_PROBE_CODE = (
    "import importlib.metadata as m, pandas, numpy, platform, pyarrow, sys;"  # pyarrow: the leg reads parquet
    "sys.stdout.write('\\n'.join([pandas.__version__, numpy.__version__, "
    "m.version('accessible-space'), platform.python_version(), pyarrow.__version__]) + '\\n')"
)


def _n_dkey_frames(frames: pd.DataFrame) -> int:
    """Distinct (game, period, frame) keys whose (game, frame_id) recurs in ANOTHER period of the same game:
    the frames the old accessible-space keying (frame_id alone) conflated -- the D-KEY production figure."""
    keys = frames[list(_FRAME_KEYS)].drop_duplicates()
    per = keys.groupby(["game_id", "frame_id"])["period_id"].nunique()
    collide = per[per > 1].index
    return int(keys.set_index(["game_id", "frame_id"]).index.isin(collide).sum())


def _resolve_reference_python(arg: str | None) -> str:
    """The pandas-2 + accessible-space==2.0.15 interpreter for the reference leg (a DOCUMENTED
    PREREQUISITE; never auto-provisioned inside a clean-tree-gated run). Fail loud if absent."""
    p = arg or os.environ.get("SK_DAS_REFERENCE_PYTHON")
    if not p or not Path(p).is_file():
        raise SystemExit(
            "reference python not found; pass --reference-python or set SK_DAS_REFERENCE_PYTHON to a "
            f"pandas<3 + accessible-space==2.0.15 interpreter. Provision it with:\n    {_PROVISION_HINT}"
        )
    return p


def _probe_reference_env(reference_python: str) -> dict[str, str]:
    """Invoke the reference interpreter ONCE before the corpus pass; return its version strings (stamped
    into the artifact) and raise via ``_check_reference_env`` on pandas>=3 or a wrong accessible-space. Its stderr is
    not captured: a missing package (pyarrow: the leg reads parquet) shows its ImportError, and the run stops."""
    out = subprocess.run(  # noqa: S603 -- resolved documented-prerequisite interpreter + fixed probe code
        [reference_python, "-c", _PROBE_CODE], stdout=subprocess.PIPE, text=True, check=True
    )
    pv, nv, av, pyv, pav = [s for s in out.stdout.splitlines() if s][:5]
    _check_reference_env(pv, av)
    return {"pandas": pv, "numpy": nv, "accessible_space": av, "python": pyv, "pyarrow": pav}


def _reference_leg_subprocess(
    frames: pd.DataFrame, *, reference_python: str, repeat: int = 1, infer_direction: bool = False
) -> dict[str, np.ndarray]:
    """Marshal one match's scored frames to a temp parquet OUTSIDE the repo tree (an in-tree write would
    trip the clean-tree guard, ADR-037), run the reference module under ``reference_python``, and read
    team/player AS+DAS back. Raise on a non-zero exit or missing output -- never a silently-empty
    reference leg that would read as a vacuous parity pass."""
    d = Path(tempfile.mkdtemp(prefix="das_ref_"))
    try:
        in_pq = d / "in.parquet"
        frames.to_parquet(in_pq)
        subprocess.run(  # noqa: S603 -- resolved documented-prerequisite interpreter + our own module path
            [
                reference_python,
                str(_REFERENCE_MODULE),
                str(in_pq),
                str(d),
                str(repeat),
                "1" if infer_direction else "0",
            ],
            check=True,
        )
        team = read_parquet_file(d / "team.parquet")
        player = read_parquet_file(d / "player.parquet")
        return {
            "team_keys": team[list(_FRAME_KEYS)].to_numpy(),
            "team_as": team["as"].to_numpy(dtype=float),
            "team_das": team["das"].to_numpy(dtype=float),
            "player_keys": player[[*_FRAME_KEYS, "player_id"]].to_numpy(),
            "player_as": player["as"].to_numpy(dtype=float),
            "player_das": player["das"].to_numpy(dtype=float),
            # the reference library's in-process compute time (a 0-d array keeps the annotation true)
            "compute_s": np.asarray(
                json.loads((d / "timing.json").read_text(encoding="utf-8"))["compute_s"], dtype=float
            ),
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _scored_frames(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """The production scoring set: the frames each action LINKS to (spec 7.2).

    Real corpus actions carry ``time_seconds`` (not ``frame_id``), so the link is time-based
    (``link_actions_to_frames``, ADR-004) and the scored set is the union of linked ``(period_id,
    frame_id)`` frames -- NOT every frame in the match (a full match is ~1e6 frames; scoring all of
    them is both wrong per spec and ruinously expensive). When ``actions`` already carries a
    ``frame_id`` (the golden/test fixture, pre-linked) it is used directly.
    """
    if actions is None:
        return frames.reset_index(drop=True)
    if "frame_id" in getattr(actions, "columns", ()):
        linked_ids = {int(v) for v in pd.to_numeric(actions["frame_id"], errors="coerce").dropna()}
        return (
            frames[frames["frame_id"].isin(linked_ids)].reset_index(drop=True)
            if linked_ids
            else frames.reset_index(drop=True)
        )

    from silly_kicks.id_compat import align_join_keys
    from silly_kicks.tracking import link_actions_to_frames
    from silly_kicks.tracking._link_identity import frame_join_keys, pointers_with_action_columns

    pointers, _report = link_actions_to_frames(actions, frames, on_low_coverage="ignore")
    # each pointer reads its action's frame keys BY POSITION, and the restriction keys on (game_id, period_id,
    # frame_id) (spec 2026-11-08 tracking-batch section 4.9 W9.4, R8): (period_id, frame_id) names a frame of
    # every game in `frames`
    keys = frame_join_keys(actions, frames)
    linked = pointers_with_action_columns(actions, pointers, keys[:-1])
    linked = linked.loc[linked["frame_id"].notna(), keys].drop_duplicates()
    if linked.empty:
        return frames.iloc[0:0].reset_index(drop=True)
    linked["period_id"] = linked["period_id"].astype(frames["period_id"].dtype)
    linked["frame_id"] = linked["frame_id"].astype(frames["frame_id"].dtype)
    if "game_id" in keys:
        frames, linked = align_join_keys(frames, linked, ["game_id"])
    return frames.merge(linked, on=keys, how="inner").reset_index(drop=True)


def _prepare_possession(frames: pd.DataFrame) -> pd.DataFrame:
    """Derive ``team_in_possession`` (+ ``ball_carrier_player_id``) if the frames lack it -- the DAS
    caller prerequisite every consumer runs (ADR-004). Raw pining tracking carries velocity + goalkeeper
    flags but NOT possession, so the driver derives it here; the golden/test fixture already has it and
    is passed through unchanged."""
    if "team_in_possession" in frames.columns:
        return frames
    from silly_kicks.tracking import derive_team_in_possession, infer_ball_carrier

    return derive_team_in_possession(frames, infer_ball_carrier(frames))


def _abs_rel(ref: np.ndarray, native: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Elementwise absolute and relative abs-diff (relative to |ref|, NaN when ref==0)."""
    absd = np.abs(ref - native)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(ref) > 0, absd / np.abs(ref), np.nan)
    return absd, rel


_LegT = TypeVar("_LegT")


def _time_leg(fn: Callable[[], _LegT], *, repeat: int = 1) -> tuple[_LegT, float]:
    """Run ``fn`` and return ``(result, elapsed_seconds)`` (best wall time over ``repeat`` runs)."""
    t0 = time.perf_counter()
    result = fn()
    best = time.perf_counter() - t0
    for _ in range(max(0, repeat - 1)):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return result, best


def _numba_available() -> bool:
    """The DAS family dispatch (HFU spec 13.2): False only under ``SILLY_KICKS_DAS_FORCE_NUMPY=1``; a missing numba
    raises ``NumbaUnavailableError`` (numba is core), so the numba leg is never skipped silently."""
    from silly_kicks import _numba_dispatch

    return _numba_dispatch.use_numba("DAS")


def _measure_match(item, *, reference_leg, inferred_leg=None, direction_col: str | None = None) -> pd.DataFrame:
    """One match -> a long shard: one ``team`` row per scored frame, one ``player`` row per player per
    scored frame, one ``match`` row of per-match scalars (timings, reason counts). EMPTY (columns
    present) when the match scores nothing -- "ran, produced nothing", never a crash that loses the pass.
    """
    provider, actions, frames = item[0], item[2], item[3]
    if frames is None or len(frames) == 0:
        return pd.DataFrame(columns=_EMITTED_SHARD_COLUMNS)
    scored = _scored_frames(actions, frames)
    if scored.empty:
        return pd.DataFrame(columns=_EMITTED_SHARD_COLUMNS)
    scored = _prepare_possession(scored)
    scored = _direction_column(scored, direction_col=direction_col)
    n_scored = int(scored[list(_FRAME_KEYS)].drop_duplicates().shape[0])
    # The match row's game_id is the frames' game (int), matching the team/player rows -- so the shard's
    # game_id column stays one dtype (a mixed int/str object column is unwritable to parquet) and the
    # reduce's distinct-game count is meaningful. match_id (item[1]) may be a different string token.
    match_game_id = scored["game_id"].iloc[0]

    # Legs, timed. Reference and native numpy are compared for parity; periodic gives the quad shift.
    (ref, t_ref) = _time_leg(lambda: reference_leg(scored))
    ((np_team, np_player, packed), t_np) = _time_leg(lambda: _run_native(scored, _REFERENCE_PARAMS, engine="numpy"))
    if _numba_available():
        ((nb_team, nb_player, _r), t_nb) = _time_leg(lambda: _run_native(scored, _REFERENCE_PARAMS, engine="numba"))
    else:
        nb_team = nb_player = None
        t_nb = np.nan
    ((per_team, _pp, _r2), t_per) = _time_leg(lambda: _run_native(scored, DAS_PARAMS, engine="numpy"))

    flags = _frame_flags(packed)  # per-frame reason + D-OFF, merged onto each parity row for the reduce
    rows: list[dict] = []
    rows += _team_rows(provider, ref, np_team, nb_team, per_team, flags)
    rows += _player_rows(provider, ref, np_player, nb_player, flags)

    reason_counts = pd.Series(packed.reason).map(_REASON_COLS).value_counts().to_dict()
    match_row = {
        "grain": "match",
        "provider": provider,
        "game_id": match_game_id,
        "n_scored_frames": n_scored,
        "ms_frame_ref": 1e3 * t_ref / n_scored if n_scored else np.nan,
        "ms_frame_numpy": 1e3 * t_np / n_scored if n_scored else np.nan,
        "ms_frame_numba": (1e3 * t_nb / n_scored if (n_scored and np.isfinite(t_nb)) else np.nan),
        "ms_frame_periodic": 1e3 * t_per / n_scored if n_scored else np.nan,
    }
    for col in _REASON_COLS.values():
        match_row[col] = int(reason_counts.get(col, 0))
    # Match rows carry no per-frame reason; set OK so the column stays a clean uint8 (a mixed uint8/NaN
    # object column is unwritable to parquet). The reduce reads reason on team/player rows only (it
    # filters by grain first).
    n_dkey = _n_dkey_frames(scored)
    n_cmp = n_dis = 0
    if inferred_leg is not None:
        inf = inferred_leg(scored)
        a = _join_on_keys(
            ref["team_keys"],
            {"r": ref["team_das"]},
            pd.DataFrame(
                {
                    "game_id": inf["team_keys"][:, 0],
                    "period_id": inf["team_keys"][:, 1],
                    "frame_id": inf["team_keys"][:, 2],
                    "i": inf["team_das"],
                }
            ),
            list(_FRAME_KEYS),
        )
        both = np.isfinite(a["r"].to_numpy(float)) & np.isfinite(a["i"].to_numpy(float))
        r, i = a["r"].to_numpy(float)[both], a["i"].to_numpy(float)[both]
        n_cmp, n_dis = int(both.sum()), int((np.abs(i - r) > 1e-9 * np.maximum(1.0, np.abs(r))).sum())
    match_row.update(
        {
            "n_dkey_frames": n_dkey,
            "n_dir_compared": n_cmp if inferred_leg is not None else np.nan,
            "n_dir_disagree": n_dis if inferred_leg is not None else np.nan,
        }
    )
    match_row["reason"] = int(Reason.OK)
    rows.append(match_row)

    shard = pd.DataFrame(rows).reindex(columns=_EMITTED_SHARD_COLUMNS)
    shard["reason"] = shard["reason"].astype("uint8")
    return shard


def _join_on_keys(ref_keys, ref_vals: dict, native: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    """Align the reference arrays (keyed by ``ref_keys``) to a native tidy frame on the shared keys.

    The reference keys may be an object array (production ``_reference_leg_subprocess``) while native keys are
    typed; cast each key column to the native dtype so the merge aligns (an int-vs-object key silently
    matches NOTHING and the parity would read as a vacuous zero-row join)."""
    ref_df = pd.DataFrame(ref_keys, columns=key_cols)
    for c in key_cols:
        ref_df[c] = ref_df[c].astype(native[c].dtype)
    for name, arr in ref_vals.items():
        ref_df[name] = arr
    return ref_df.merge(native, on=key_cols, how="inner", suffixes=("_ref", "_nat"))


def _team_rows(provider, ref, np_team, nb_team, per_team, flags) -> list[dict]:
    merged = _join_on_keys(
        ref["team_keys"],
        {"ref_as": ref["team_as"], "ref_das": ref["team_das"]},
        np_team,
        list(_FRAME_KEYS),
    )
    if nb_team is not None:
        merged = merged.merge(
            nb_team.rename(columns={"team_das": "nb_das", "team_as": "nb_as"})[[*_FRAME_KEYS, "nb_das", "nb_as"]],
            on=list(_FRAME_KEYS),
            how="left",
        )
    merged = merged.merge(
        per_team.rename(columns={"team_das": "per_das"})[[*_FRAME_KEYS, "per_das"]], on=list(_FRAME_KEYS), how="left"
    )
    merged = merged.merge(flags, on=list(_FRAME_KEYS), how="left")
    abs_das, rel_das = _abs_rel(merged["ref_das"].to_numpy(), merged["team_das"].to_numpy())
    abs_as, rel_as = _abs_rel(merged["ref_as"].to_numpy(), merged["team_as"].to_numpy())
    nb = merged["nb_das"].to_numpy() if "nb_das" in merged.columns else np.full(len(merged), np.nan)
    nb_as = merged["nb_as"].to_numpy() if "nb_as" in merged.columns else np.full(len(merged), np.nan)
    rows = []
    for i in range(len(merged)):
        rows.append(
            {
                "grain": "team",
                "provider": provider,
                "game_id": merged["game_id"].iloc[i],
                "period_id": merged["period_id"].iloc[i],
                "frame_id": merged["frame_id"].iloc[i],
                "abs_das": abs_das[i],
                "rel_das": rel_das[i],
                "abs_as": abs_as[i],
                "rel_as": rel_as[i],
                "finite_ref": bool(np.isfinite(merged["ref_das"].iloc[i])),
                "finite_native": bool(np.isfinite(merged["team_das"].iloc[i])),
                "quad_shift_das": float(merged["per_das"].iloc[i] - merged["ref_das"].iloc[i]),
                "numba_minus_numpy_das": float(nb[i] - merged["team_das"].iloc[i]) if np.isfinite(nb[i]) else np.nan,
                "numba_minus_numpy_as": (
                    float(nb_as[i] - merged["team_as"].iloc[i]) if np.isfinite(nb_as[i]) else np.nan
                ),
                "reason": int(merged["reason"].iloc[i]),
            }
        )
    return rows


def _player_rows(provider, ref, np_player, nb_player, flags) -> list[dict]:
    merged = _join_on_keys(
        ref["player_keys"],
        {"ref_as": ref["player_as"], "ref_das": ref["player_das"]},
        np_player,
        [*_FRAME_KEYS, "player_id"],
    )
    if nb_player is not None:
        nb_cols = nb_player.rename(columns={"player_das": "nb_das", "player_as": "nb_as"})
        merged = merged.merge(
            nb_cols[[*_FRAME_KEYS, "player_id", "nb_das", "nb_as"]], on=[*_FRAME_KEYS, "player_id"], how="left"
        )
    nb_d = merged["nb_das"].to_numpy(float) if "nb_das" in merged.columns else np.full(len(merged), np.nan)
    nb_a = merged["nb_as"].to_numpy(float) if "nb_as" in merged.columns else np.full(len(merged), np.nan)
    merged = merged.merge(flags, on=list(_FRAME_KEYS), how="left")
    abs_das, rel_das = _abs_rel(merged["ref_das"].to_numpy(), merged["player_das"].to_numpy())
    abs_as, rel_as = _abs_rel(merged["ref_as"].to_numpy(), merged["player_as"].to_numpy())
    rows = []
    for i in range(len(merged)):
        rows.append(
            {
                "grain": "player",
                "provider": provider,
                "game_id": merged["game_id"].iloc[i],
                "period_id": merged["period_id"].iloc[i],
                "frame_id": merged["frame_id"].iloc[i],
                "player_id": merged["player_id"].iloc[i],
                "abs_das": abs_das[i],
                "rel_das": rel_das[i],
                "abs_as": abs_as[i],
                "rel_as": rel_as[i],
                "finite_ref": bool(np.isfinite(merged["ref_das"].iloc[i])),
                "finite_native": bool(np.isfinite(merged["player_das"].iloc[i])),
                "numba_minus_numpy_das": (
                    float(nb_d[i] - merged["player_das"].iloc[i]) if np.isfinite(nb_d[i]) else np.nan
                ),
                "numba_minus_numpy_as": (
                    float(nb_a[i] - merged["player_as"].iloc[i]) if np.isfinite(nb_a[i]) else np.nan
                ),
                "reason": int(merged["reason"].iloc[i]),
            }
        )
    return rows


# --------------------------------------------------------------------------------------------------
# Reduce (corpus statistics over ALL shards, per provider).
# --------------------------------------------------------------------------------------------------


def _pct(values, q: float) -> float:
    """Percentile over finite values (accepts a Series or array); NaN on an empty/all-NaN input."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def _grade_grain(df: pd.DataFrame) -> dict:
    """max / p99 / p50 of absolute + relative abs-diff for DAS and AS on a team- or player-grain slice."""
    return {
        out: {
            "abs": {
                "max": _pct(df[f"abs_{out}"], 100),
                "p99": _pct(df[f"abs_{out}"], 99),
                "p50": _pct(df[f"abs_{out}"], 50),
            },
            "rel": {
                "max": _pct(df[f"rel_{out}"], 100),
                "p99": _pct(df[f"rel_{out}"], 99),
                "p50": _pct(df[f"rel_{out}"], 50),
            },
        }
        for out in ("das", "as")
    }


def _n_outside_golden_bound(abs_d, rel_d, tol: float, extra=None) -> int:
    """Rows violating ``|native - ref| <= tol + tol * |ref|`` (np.allclose with rtol = atol = tol).

    ``|ref|`` is recovered from the shard pair (``rel = abs / |ref|``; NaN when ``ref == 0``, where the
    bound is ``atol`` alone). ``extra`` adds ``|numba - numpy|``, so ``abs + extra`` bounds
    ``|numba - ref|`` by the triangle inequality (a conservative count). Non-finite rows are
    finite-mask cases, counted by ``finite_mask_mismatches``.
    """
    a = np.asarray(abs_d, dtype=float)
    r = np.asarray(rel_d, dtype=float)
    dist = a + np.abs(np.asarray(extra, dtype=float)) if extra is not None else a
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_mag = np.where(np.isfinite(r) & (r > 0), a / r, 0.0)
    return int((np.isfinite(dist) & (dist > tol + tol * ref_mag)).sum())


def _clean_ok(g: pd.DataFrame) -> pd.DataFrame:
    """The scoreable rows of a team-/player-grain slice: ``reason == Reason.OK``.

    A non-OK frame yields native NaN vs a fictional reference value (a finite-mask mismatch), so the
    headline grade and the finite-mask check run over the OK rows only; the per-class NaN-degrade
    accounting is the match rows' ``reason_counts``. Cast through the NULLABLE ``Int64`` first: on a
    grain-mixed ``concat`` the ``reason`` column arrives object-typed with NaN, and a plain object
    ``.fillna`` downcast is deprecated in pandas 3.
    """
    if g.empty:
        return g
    reason = g["reason"].astype("Int64").fillna(int(Reason.OK)).astype("int64")
    return g[reason == int(Reason.OK)]


def reduce_parity(shards: list[pd.DataFrame]) -> dict:
    """Corpus parity/perf statistics per provider (spec 7.2). Empty shards -> ``{}``.

    The headline ``team``/``player`` grades and the finite-mask mismatch run over the scoreable
    (``reason == OK``) rows only (the mismatch must then read 0); the NaN-degrade classes (D-BALLNAN,
    D-POSSABSENT, ...) are accounted for by ``reason_counts``. There is no divergence-exclusion block: the
    reference leg respects offside (it runs faithfully in the pandas-2 subprocess) and keys frames
    collision-free, so the former D-OFF / D-KEY classes do not arise.
    """
    if not shards:
        return {}
    combined = pd.concat(shards, ignore_index=True)
    if combined.empty:
        return {}
    out: dict = {}
    for provider, sub in combined.groupby("provider"):
        team = sub[sub["grain"] == "team"].copy()
        player = sub[sub["grain"] == "player"].copy()
        match = sub[sub["grain"] == "match"]
        team_ok = _clean_ok(team)
        player_ok = _clean_ok(player)

        def _mask_mismatch(g: pd.DataFrame) -> int:
            return int((g["finite_ref"].astype("boolean") != g["finite_native"].astype("boolean")).sum())

        quad = team["quad_shift_das"].abs()
        nbmax = team["numba_minus_numpy_das"].abs()
        out[str(provider)] = {
            "team": _grade_grain(team_ok) if not team_ok.empty else {},
            "player": _grade_grain(player_ok) if not player_ok.empty else {},
            "finite_mask_mismatches": {"team": _mask_mismatch(team_ok), "player": _mask_mismatch(player_ok)},
            "quadrature_shift_das": {"median": _pct(quad, 50), "p90": _pct(quad, 90), "max": _pct(quad, 100)},
            "numba_vs_numpy_das_max_abs": _pct(nbmax, 100),
            "numba_vs_numpy_max_abs": {
                grain: {o: _pct(g[f"numba_minus_numpy_{o}"].abs(), 100) for o in ("das", "as")}
                for grain, g in (("team", team_ok), ("player", player_ok))
            },
            "n_outside_golden_bound": {
                eng: {
                    grain: {
                        o: _n_outside_golden_bound(
                            g[f"abs_{o}"],
                            g[f"rel_{o}"],
                            tol,
                            extra=(g[f"numba_minus_numpy_{o}"] if eng == "numba" else None),
                        )
                        for o in ("das", "as")
                    }
                    for grain, g in (("team", team_ok), ("player", player_ok))
                }
                for eng, tol in (("numpy", _GOLDEN_TOL_NUMPY), ("numba", _GOLDEN_TOL_NUMBA))
            },
            # CCC-PLAN-23: how many FINITE numba comparisons each cell actually made -- a NaN diff (empty or
            # misaligned numba merge) is "not compared", so a vacuous cell reads 0 here, never "clean".
            "numba_compared": {
                grain: {o: int(np.isfinite(g[f"numba_minus_numpy_{o}"].to_numpy(float)).sum()) for o in ("das", "as")}
                for grain, g in (("team", team_ok), ("player", player_ok))
            },
            "finite_counts": {
                grain: {
                    "ref": int(g["finite_ref"].astype(bool).sum()),
                    "native": int(g["finite_native"].astype(bool).sum()),
                    "rows": len(g),
                }
                for grain, g in (("team", team), ("player", player))
            },
            "d_key_frames": int(match["n_dkey_frames"].fillna(0).sum()),
            "direction": {
                "n_compared": int(match["n_dir_compared"].fillna(0).sum()),
                "n_disagree": int(match["n_dir_disagree"].fillna(0).sum()),
            },
            "timings_ms_per_frame": {
                leg: _pct(match[f"ms_frame_{leg}"], 50) for leg in ("ref", "numpy", "numba", "periodic")
            },
            "reason_counts": {col: int(match[col].fillna(0).sum()) for col in _REASON_COLS.values()},
            "n_scored_frames": int(match["n_scored_frames"].fillna(0).sum()),
            "n_matches_scored": int(match["game_id"].nunique()),
        }
    return out


def _population(refs, scored_providers: dict, manifest: dict, *, accounted: int) -> dict:
    """Matches listed / scored / excluded per provider (spec 7.2). SB360 is structurally unscoreable
    (velocity-less freeze-frames, ADR-063): recorded, not silently dropped."""
    listed: dict[str, int] = {}
    for ref in refs:
        listed[ref.provider] = listed.get(ref.provider, 0) + 1
    return {
        "listed_per_provider": listed,
        # every listed key has a shard or an exclusion marker (else the reduce refused before this point)
        "accounted": accounted,
        "scored_per_provider": scored_providers,
        "excluded": {
            "attempted": manifest.get("n_attempted"),
            "failed": manifest.get("n_failed"),
            "excluded": manifest.get("n_excluded"),
            "note": (
                "SB360 freeze-frames are velocity-less (ADR-063) -> structurally unscoreable; excluded and recorded."
            ),
        },
    }


_PATH_TIMING_MODULE = Path(__file__).resolve().parent / "_das_path_timing.py"
#: The per-run memory ceiling (GiB) for the add_das / das_xfns path legs. The OLD path's das_xfns needed
#: 113.4 GiB on an IDSSE match and was OOM-killed inside a 110G cap on a GS match (combined-cycle Phase B);
#: a run that hits the ceiling is recorded as not fitting, never allowed to take the box down.
_PATH_MEMORY_LIMIT_GIB = 100.0
_COORD_COLS = ("x", "y", "z", "vx", "vy", "speed", "x_smoothed", "y_smoothed")
_FOREIGN_CPU_MAX = 0.05  # contention gate: other processes' CPU over the whole benchmark


def _sweep_counts() -> list[int]:
    """The `_THREAD_SWEEP` counts this box can run (numba refuses more threads than CPUs)."""
    return [k for k in _THREAD_SWEEP if k <= (os.cpu_count() or 1)]


def _benchmark_match_ids(sample_path: Path) -> dict[str, list[str]]:
    """The benchmark population IS the sample file whose SHA-256 the artifact records (list-matches shape)."""
    return _load_match_ids(json.loads(Path(sample_path).read_text(encoding="utf-8")))


def _old_path_frames(frames: pd.DataFrame) -> pd.DataFrame:
    """The frames as the pre-F1b (4.127.0) path stored them: float64 coords, no category ids."""
    out = frames.copy()
    for c in _COORD_COLS:
        if c in out.columns:
            out[c] = out[c].astype("float64")
    for c in ("team_id", "player_id"):
        if c in out.columns and isinstance(out[c].dtype, pd.CategoricalDtype):
            integer = pd.api.types.is_integer_dtype(out[c].cat.categories.dtype)
            out[c] = out[c].astype(object).astype("Int64") if integer else out[c].astype(object)
    return out


def _path_subprocess(
    frames,
    actions,
    *,
    python: str,
    repeat: int,
    expect_native: bool,
    memory_limit_gib: float = _PATH_MEMORY_LIMIT_GIB,
) -> dict:
    """Time add_das / das_xfns in a pandas-2 interpreter; refuse unless it ran the expected engine.

    The timing module enforces ``memory_limit_gib`` on itself and, above it, returns what finished plus an
    ``over_memory`` record (a result, not a failure).
    """
    d = Path(tempfile.mkdtemp(prefix="das_path_"))
    try:
        frames.to_parquet(d / "frames.parquet")
        actions.to_parquet(d / "actions.parquet")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        if expect_native:  # the new path runs THIS checkout (the job image holds no code; owner ruling 29 revised)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        subprocess.run(  # noqa: S603 -- resolved prerequisite interpreter + our own module path
            [python, str(_PATH_TIMING_MODULE), str(d), str(d), str(repeat), str(float(memory_limit_gib))],
            check=True,
            env=env,
        )
        timing = json.loads((d / "timing.json").read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if bool(timing.get("native")) is not expect_native:
        which = "new" if expect_native else "old"
        raise SystemExit(
            f"the {which} path interpreter ran native={timing.get('native')} (silly-kicks {timing.get('silly_kicks')})"
        )
    return timing


def _keeper_counterfactual(scored: pd.DataFrame, shift_m: float = 1.0) -> tuple[pd.DataFrame, bool]:
    """The gkdv-shaped pair leg: every defending keeper moved +shift_m in x (kinematics only)."""
    from silly_kicks.id_compat import ids_differ

    cf = scored.copy()
    tip = cf["team_in_possession"]
    moved = (
        cf["is_goalkeeper"].fillna(False).astype(bool).to_numpy()
        & ~cf["is_ball"].astype(bool).to_numpy()
        & tip.notna().to_numpy()
        & ids_differ(cf["team_id"], tip).to_numpy()
    )
    if moved.any():
        cf.loc[moved, "x"] = (cf.loc[moved, "x"].astype("float64") + shift_m).astype(cf["x"].dtype)
    return cf, bool(moved.any())


def _bench_match(
    item,
    *,
    reference_python: str,
    old_path_python: str,
    new_path_python: str,
    repeat: int,
    memory_limit_gib: float = _PATH_MEMORY_LIMIT_GIB,
) -> dict:
    """One match's spec 4.2 legs, best-of-``repeat`` after a warm-up. No match id is recorded.

    A path leg that hits ``memory_limit_gib`` records what finished plus ``<new|old>_path_over_memory``
    (phase, limit, peak); its missing time drops that match from that speedup only.
    """
    from silly_kicks.tracking._das import get_individual_das, individual_das_paired
    from silly_kicks.tracking._das_engine import compute_das
    from silly_kicks.tracking._das_pack import pack_frames

    provider, _match_id, actions, frames = item
    scored = _direction_column(_prepare_possession(_scored_frames(actions, frames)), direction_col=None)
    n = int(scored[list(_FRAME_KEYS)].drop_duplicates().shape[0])
    row: dict = {"provider": provider, "n_scored_frames": n}
    if n == 0:
        return row
    ref = _reference_leg_subprocess(scored, reference_python=reference_python, repeat=repeat)
    row["ms_frame_ref"] = 1e3 * ref["compute_s"] / n
    _, t = _time_leg(lambda: _run_native(scored, _REFERENCE_PARAMS, engine="numpy"), repeat=repeat)
    row["ms_frame_numpy"] = 1e3 * t / n
    _run_native(scored, _REFERENCE_PARAMS, engine="numba")  # JIT warm-up, untimed
    _, t = _time_leg(lambda: _run_native(scored, _REFERENCE_PARAMS, engine="numba"), repeat=repeat)
    row["ms_frame_numba_serial"] = 1e3 * t / n
    packed = pack_frames(scored, attacking_direction_col=_DIR_COL)
    _, t = _time_leg(lambda: compute_das(packed, DAS_PARAMS, engine="numpy"), repeat=repeat)
    row["ms_frame_numpy_periodic"] = 1e3 * t / n
    threads = {}
    for k in _sweep_counts():
        compute_das(packed, DAS_PARAMS, engine="numba", n_threads=k)  # prange compiles separately
        _, t = _time_leg(lambda k=k: compute_das(packed, DAS_PARAMS, engine="numba", n_threads=k), repeat=repeat)
        threads[str(k)] = 1e3 * t / n
    row["numba_threads_ms_frame"] = threads
    # add_das refuses frames without team_in_possession and raw pining frames lack it: derive it (the caller
    # prerequisite, untimed) once, so both path legs time the same input.
    old_frames = _old_path_frames(_prepare_possession(frames))
    for which, python, native in (("new", new_path_python, True), ("old", old_path_python, False)):
        t = _path_subprocess(
            old_frames, actions, python=python, repeat=repeat, expect_native=native, memory_limit_gib=memory_limit_gib
        )
        for leg in ("add_das", "das_xfns"):
            if f"{leg}_s" in t:
                row[f"{leg}_{which}_s"] = t[f"{leg}_s"]
        if t.get("over_memory"):
            row[f"{which}_path_over_memory"] = {k: t.get(k) for k in ("phase", "limit_gib", "peak_gib")}
        row[f"pandas_{which}"] = t["pandas"]
    cf, any_moved = _keeper_counterfactual(scored)
    if any_moved:
        _, row["paired_s"] = _time_leg(
            lambda: individual_das_paired(scored, cf, attacking_direction_col=_DIR_COL), repeat=repeat
        )
        _, row["independent_s"] = _time_leg(
            lambda: (
                get_individual_das(scored, attacking_direction_col=_DIR_COL),
                get_individual_das(cf, attacking_direction_col=_DIR_COL),
            ),
            repeat=repeat,
        )
    return row


def summarize_benchmark(rows: list[dict]) -> dict:
    """The spec 4.2 figures (pure). ms/frame legs: ratio of medians; per-match legs: median ratio.

    A path-leg speedup uses the matches where BOTH paths finished that call; ``speedup_n`` says how many,
    and ``<old|new>_path_over_memory`` counts per provider the matches whose path leg hit the ceiling.
    """
    ok = [r for r in rows if r.get("n_scored_frames")]

    def med(key):
        return float(np.median([r[key] for r in ok]))

    def speedup(leg: str) -> tuple[float | None, int]:
        both = [r[f"{leg}_old_s"] / r[f"{leg}_new_s"] for r in ok if f"{leg}_old_s" in r and f"{leg}_new_s" in r]
        return (float(np.median(both)) if both else None), len(both)

    def over_memory(which: str) -> dict[str, int]:
        hits: dict[str, int] = {}
        for r in ok:
            if f"{which}_path_over_memory" in r:
                hits[str(r["provider"])] = hits.get(str(r["provider"]), 0) + 1
        return hits

    ref, npy, nb = med("ms_frame_ref"), med("ms_frame_numpy"), med("ms_frame_numba_serial")
    counts = sorted({k for r in ok for k in r["numba_threads_ms_frame"]}, key=int)  # those the box could run
    tk = {k: float(np.median([r["numba_threads_ms_frame"][k] for r in ok])) for k in counts}
    paired = [r["paired_s"] / r["independent_s"] for r in ok if "paired_s" in r]
    (add_sp, add_n), (xfn_sp, xfn_n) = speedup("add_das"), speedup("das_xfns")
    return {
        "ref_over_numba_serial": ref / nb,
        "ref_over_numpy": ref / npy,
        "prange_efficiency": {k: tk["1"] / (int(k) * v) for k, v in tk.items()},
        "add_das_speedup": add_sp,
        "das_xfns_speedup": xfn_sp,
        "speedup_n": {"add_das": add_n, "das_xfns": xfn_n},
        "old_path_over_memory": over_memory("old"),
        "new_path_over_memory": over_memory("new"),
        "paired_over_independent": float(np.median(paired)) if paired else None,
        "ms_frame_median": {"ref": ref, "numpy": npy, "numba_serial": nb},
        "seconds_per_frame": {"numba_serial": tk["1"] / 1e3, "numpy": med("ms_frame_numpy_periodic") / 1e3},
        "n_matches": len(ok),
    }


def _foreign_cpu_fraction(*, busy0: float, busy1: float, own0: float, own1: float, elapsed: float, ncpu: int) -> float:
    """Other processes' share of the machine over the run: (machine busy - own) / (elapsed * ncpu)."""
    return max(0.0, (busy1 - busy0) - (own1 - own0)) / (elapsed * ncpu)


def _cpu_snapshot() -> tuple[float, float] | None:
    """(machine busy cpu-seconds from /proc/stat, own+children cpu-seconds); None off Linux."""
    if sys.platform == "win32":
        return None
    import resource

    fields = Path("/proc/stat").read_text(encoding="ascii").splitlines()[0].split()[1:]
    vals = [int(v) for v in fields]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
    busy = (sum(vals) - idle) / os.sysconf("SC_CLK_TCK")
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return busy, me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime


def _peak_rss_bytes() -> dict | None:
    if sys.platform == "win32":
        return None
    import resource

    return {
        "self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
    }


def _loadavg() -> float | None:
    return None if sys.platform == "win32" else os.getloadavg()[0]


def run_benchmark(
    refs,
    load,
    *,
    prov: dict,
    reference_python: str,
    old_path_python: str,
    new_path_python: str,
    repeat: int,
    sample_sha256: str,
    memory_limit_gib: float = _PATH_MEMORY_LIMIT_GIB,
) -> dict:
    """The benchmark artifact (spec 12 D1): run ALONE after every other process. Provider-only rows."""
    snap0, t0, load0 = _cpu_snapshot(), time.perf_counter(), _loadavg()
    rows = [
        _bench_match(
            load(ref),
            reference_python=reference_python,
            old_path_python=old_path_python,
            new_path_python=new_path_python,
            repeat=repeat,
            memory_limit_gib=memory_limit_gib,
        )
        for ref in refs
    ]
    snap1, elapsed = _cpu_snapshot(), time.perf_counter() - t0
    foreign = (
        _foreign_cpu_fraction(
            busy0=snap0[0], busy1=snap1[0], own0=snap0[1], own1=snap1[1], elapsed=elapsed, ncpu=os.cpu_count() or 1
        )
        if snap0 and snap1
        else None
    )
    out = {
        "summary": summarize_benchmark(rows),
        "path_memory_limit_gib": float(memory_limit_gib),
        "per_match": rows,
        "sample_sha256": sample_sha256,
        "repeat": repeat,
        "thread_sweep": _sweep_counts(),
        "peak_rss_bytes": _peak_rss_bytes(),
        "contention": {
            "foreign_cpu_fraction": foreign,
            "max": _FOREIGN_CPU_MAX,
            "loadavg_1m": {"before": load0, "after": _loadavg()},
        },
        "reference_env": _probe_reference_env(reference_python),
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
        "run_platform": prov.get("platform"),
        "run_machine": prov.get("machine"),
        "input_contract": input_contract(),
    }
    return out


# --------------------------------------------------------------------------------------------------
# CLI.
# --------------------------------------------------------------------------------------------------


def _load_match_ids(spec: list[dict]) -> dict[str, list[str]]:
    """Group a ``--list-matches``-shaped list (``[{"provider", "match_id"}, ...]``) into the
    ``{provider: [match_id, ...]}`` mapping that ``staged_source(match_ids=)`` filters by.

    Selection then flows through ``_wanted_for_provider`` -- the SAME rule ``for_each`` resumes on -- so
    an owner can split ``--list-matches`` into N subsets and run N processes against ONE resumable shard
    root (each does its own matches; resume-before-load skips the rest), turning the ~14 CPU-hour
    sequential reference leg into a parallel pass.
    """
    out: dict[str, list[str]] = {}
    for entry in spec:
        out.setdefault(str(entry["provider"]), []).append(str(entry["match_id"]))
    return out


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move; owner ruling 26) ---------------------------------------------

_REPO = Path(__file__).resolve().parent.parent


def _checkout(path: str) -> Path:
    q = Path(path)
    return q if q.is_absolute() else _REPO / q


def _providers(params) -> list[str]:
    return [x for x in params["providers"].split(",") if x]


def _selection(params) -> dict[str, list[str]] | None:
    """The pinned matches: the benchmark sample (``--benchmark``) or ``--match-ids-json`` (the list-matches shape)."""
    if params["benchmark"]:
        if params["match_ids_json"]:
            raise SystemExit(
                "--benchmark takes its population from --benchmark-sample-json only; drop --match-ids-json"
            )
        if not params["benchmark_sample_json"]:
            raise SystemExit("--benchmark needs --benchmark-sample-json (a fixed, seeded sample)")
        return _benchmark_match_ids(_checkout(params["benchmark_sample_json"]))
    if params["match_ids_json"]:
        return _load_match_ids(json.loads(_checkout(params["match_ids_json"]).read_text("utf-8")))
    return None


def _refs(ctx) -> list:
    """The staged matches of ``--providers`` (sliced to the pinned providers), pinned, the first ``--max-matches`` per
    provider."""
    from scripts._driver_sources import staged_source
    from scripts._partition import providers_for_slice

    p = ctx.params
    ids = _selection(p)
    refs = staged_source(
        ctx.data_root,
        p["dataset"],
        providers=providers_for_slice(_providers(p), ids),
        match_ids=ids,
        max_per_provider=p["max_matches"],
    )[0]
    if ids is not None and not refs:
        raise SystemExit(f"the pinned matches select no staged match of providers {_providers(p)}")
    return refs


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    lm = staged_load(ctx.data_root, ctx.params["dataset"], ref)
    return (lm.provider, lm.match_id, lm.actions, lm.frames)


def _reference_env_work(key, ctx) -> dict:
    """Resolve and probe the reference interpreter ONCE, before any corpus work (fail-loud on a bad or absent env);
    its versions are the run's reference provenance."""
    return _probe_reference_env(_resolve_reference_python(ctx.params["reference_python"]))


def _parity_work(item, ctx) -> pd.DataFrame:
    python = _resolve_reference_python(ctx.params["reference_python"])
    return _measure_match(
        item,
        reference_leg=functools.partial(_reference_leg_subprocess, reference_python=python),
        # das-native 7.2: the library's OWN direction inference vs the GoalMap direction (team DAS)
        inferred_leg=functools.partial(_reference_leg_subprocess, reference_python=python, infer_direction=True),
        direction_col=ctx.params["direction_col"],
    )


def _parity_reduce(results, ctx) -> pd.DataFrame:
    """Every unit's long shard in sorted-key order (the legacy sorted shard glob); the providers' int and str ids made
    storable (`combine_frames`: the reduce counts and groups them, it never joins on them)."""
    from scripts._stages import combine_frames

    parts = [results[k] for k in sorted(results)]
    return (
        combine_frames(parts, ids=("game_id", "player_id")) if parts else pd.DataFrame(columns=_EMITTED_SHARD_COLUMNS)
    )


def _benchmark_work(key, ctx) -> dict:
    p = ctx.params
    old_python = p["old_path_python"] or os.environ.get("SK_DAS_OLDPATH_PYTHON")
    new_python = p["new_path_python"] or os.environ.get("SK_DAS_NEWPATH_PYTHON")
    if not old_python or not new_python:
        raise SystemExit("--benchmark needs both pandas-2 path interpreters (old 4.127.0, new = this checkout)")
    return run_benchmark(
        _refs(ctx),
        lambda ref: _load(ref, ctx),
        prov=ctx.prov,
        reference_python=_resolve_reference_python(p["reference_python"]),
        old_path_python=old_python,
        new_path_python=new_python,
        repeat=p["repeat"],
        sample_sha256=hashlib.sha256(_checkout(p["benchmark_sample_json"]).read_bytes()).hexdigest(),
        memory_limit_gib=p["path_memory_limit_gib"],
    )


def _report(key, ctx) -> FileSet:
    p, prov = ctx.params, ctx.prov
    if p["benchmark"]:
        out = ctx.upstream("benchmark")
        print(json.dumps(out["summary"], indent=2, default=str))
        return FileSet({"performance.json": json.dumps(out, indent=2, default=str).encode("utf-8")})
    shard = ctx.upstream("parity")
    parity = reduce_parity([shard] if len(shard) else [])
    refs = _refs(ctx)
    summary = ctx.summary("parity")
    manifest = {
        "generation": ctx.tokens["parity"],
        "n_attempted": summary["n_units"],
        "n_failed": summary["n_failed"],
        "n_counters_unrecorded": 0,
        "n_excluded": summary["n_excluded"],
    }
    out = {
        "providers": parity,
        "population": _population(
            refs, {q: parity[q]["n_matches_scored"] for q in parity}, manifest, accounted=len(refs)
        ),
        **manifest,
        "run_commit": prov["commit"],
        "run_tree_dirty": bool(prov["dirty"]),
        "commit_consistent": True,  # one run: every unit is keyed on this commit (the stage tokens)
        "commits_seen": [prov["commit"]],
        "run_tree_state": prov.get("tree_state"),
        "run_platform": prov.get("platform"),
        "run_machine": prov.get("machine"),
        "reference_env": ctx.upstream("reference_env"),
        "input_contract": input_contract(),
    }
    print(json.dumps({k: v for k, v in out.items() if k != "input_contract"}, indent=2, default=str))
    return FileSet({"metrics.json": json.dumps(out, indent=2, default=str).encode("utf-8")})


_SELECTION = ("providers", "max_matches", "match_ids_json", "benchmark", "benchmark_sample_json")

PIPELINE = Pipeline(
    name="validate_das_native_parity",
    module="scripts.validate_das_native_parity",
    params=(
        Param("dataset", str, "tracking_corpus", help="the staged tracking corpus"),
        Param("providers", str, ",".join(_DEFAULT_PROVIDERS), help="providers to walk (default: velocity-bearing)"),
        Param("max_matches", int, None, help="the first N staged matches per provider"),
        Param("match_ids_json", str, None, help="a checkout file [{provider, match_id}, ...] pinning WHICH matches"),
        Param(
            "reference_python",
            str,
            None,
            help="pandas<3 + accessible-space==2.0.15 interpreter of the reference leg (else $SK_DAS_REFERENCE_PYTHON)",
        ),
        Param("direction_col", str, None, help="a frame column carrying the direction (tests); default the GoalMap"),
        Param("benchmark", flag=True, help="write performance.json over --benchmark-sample-json"),
        Param("benchmark_sample_json", str, None, help="the fixed sample ([{provider, match_id}, ...])"),
        Param("old_path_python", str, None, help="silly-kicks 4.127.0 + accessible-space 2.0.15 + pandas<3"),
        Param("new_path_python", str, None, help="this checkout installed with pandas<3"),
        Param("repeat", int, 3, help="best-of-N timing repeats (benchmark only)"),
        Param("path_memory_limit_gib", float, _PATH_MEMORY_LIMIT_GIB, help="memory ceiling per path run (benchmark)"),
    ),
    stages=(
        Stage(
            name="reference_env",
            units=lambda ctx: ["only"],
            work=_reference_env_work,
            reduce=lambda r, ctx: r["only"],
            params=("reference_python",),
        ),
        ItemStage(
            name="parity",
            refs=lambda ctx: [] if ctx.params["benchmark"] else _refs(ctx),
            key=lambda ref: ref.key,
            load=_load,
            work=_parity_work,
            needs=("reference_env",),
            reduce=_parity_reduce,
            params=(*_SELECTION, "direction_col"),
            declare=lambda q: {"metric": "das_native_parity", "schema": _SHARD_SCHEMA_VERSION},
            uses_dataset=True,
        ),
        Stage(
            name="benchmark",
            units=lambda ctx: ["only"] if ctx.params["benchmark"] else [],
            work=_benchmark_work,
            needs=("reference_env",),
            reduce=lambda r, ctx: r.get("only", {}),
            params=(*_SELECTION, "repeat", "path_memory_limit_gib"),
            uses_dataset=True,
            dataset_files=lambda ctx: [f for r in _refs(ctx) for f in r.files] if ctx.params["benchmark"] else [],
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("reference_env", "parity", "benchmark"),
            reduce=lambda r, ctx: r["only"],
            params=_SELECTION,
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
