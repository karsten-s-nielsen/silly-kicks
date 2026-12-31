"""What the xShot and xCross models share: the classifier with its files, and the serve path over frames.

Each model module gives the parts that differ: the features, the labels, the names and the bundled weights.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import _outside_stacklevel, id_set, missing_rows
from silly_kicks.id_compat import align_join_keys, canonical_id, canonical_id_series, ids_match
from silly_kicks.tracking import _geometry as _geo
from silly_kicks.tracking._ball_carrier import DEFAULT_CARRIER_PARAMS, derive_team_in_possession, infer_ball_carrier
from silly_kicks.tracking._gk_resolve import resolve_defended_goals
from silly_kicks.tracking._link_identity import (
    append_columns_by_action_row,
    pointers_with_action_columns,
    require_links_bound,
)
from silly_kicks.tracking._model_files import require_same_pitch, verify_sums, write_sums
from silly_kicks.tracking._two_arm_training import _pinned_params
from silly_kicks.tracking._velocity_availability import (
    variant_key_for_velocity,
    velocity_availability_is_mixed,
    velocity_unavailable_by_design,
)
from silly_kicks.tracking.schema import SPEED_SOURCE_UNAVAILABLE
from silly_kicks.tracking.utils import link_actions_to_frames

FeatureSet = Literal["faithful", "extended", "position_only"]
_Model = TypeVar("_Model", bound="TwoArmModel")


class IntegrityError(Exception):
    """Raised when a model artifact fails SHA-256 verification."""


def load_xgb_booster_base_score_safe(model_json_path: Path):
    """Load an xgboost Booster, defensively normalizing a bracketed ``base_score`` (TF-19 PR-2).

    xgboost 3.x serializes ``learner.learner_model_param.base_score`` as a bracketed STRING
    (e.g. ``"[2.19E-1]"``). xgboost 2.x cannot parse that and silently drops to the ``0.5``
    default -> a mis-served intercept (the whole margin is offset, predictions are wrong). The
    library supports ``xgboost>=2.0`` across the 2.x/3.x boundary, so ``load()`` normalizes the
    bracketed form to a scalar in-memory before handing it to the Booster. A scalar base_score
    (2.x-native and already-fixed bundled weights) passes straight through unchanged.
    """
    import xgboost as xgb

    booster = xgb.Booster()
    # xgboost writes model.json as UTF-8; read it as such (a booster with non-ASCII feature names
    # would raise UnicodeDecodeError under a non-UTF-8 platform default, e.g. cp1252 on Windows).
    raw = json.loads(Path(model_json_path).read_text(encoding="utf-8"))
    bs = raw.get("learner", {}).get("learner_model_param", {}).get("base_score")
    if isinstance(bs, str) and bs.startswith("[") and bs.endswith("]"):
        raw["learner"]["learner_model_param"]["base_score"] = bs.strip("[]")
        booster.load_model(bytearray(json.dumps(raw).encode()))
    else:
        booster.load_model(str(model_json_path))
    return booster


class TwoArmModel:
    """A pinned-deterministic XGBoost classifier over the features of one frame.

    Serialization is pickle-free (xgboost native booster JSON + metadata.json + SHA256SUMS). ``carrier_params`` are
    recorded so inference can resolve possession identically to training (R3). See NOTICE.
    """

    _NAME: ClassVar[str]  # the name in each message
    _EXTRA: ClassVar[str]  # the pip extra of the Hub weights
    _TYPES: ClassVar[str]  # the attribute and metadata key of the action types that the label counts
    _DEFAULT_TYPES: ClassVar[tuple[str, ...]]
    _FEATURE_NAMES: ClassVar[Mapping[str, list[str]]]
    _ALIASES: ClassVar[Mapping[str, str]] = {}

    def __init__(self, *, feature_set: FeatureSet = "faithful", params: dict | None = None) -> None:
        if feature_set == "extended":
            raise NotImplementedError("feature_set='extended' is not implemented; use 'faithful' or 'position_only'.")
        self.feature_set: FeatureSet = feature_set
        self._params = _pinned_params(params)
        self._booster = None  # xgboost.Booster after fit/load
        self.carrier_params: dict = dict(DEFAULT_CARRIER_PARAMS)
        self.horizon_seconds: float = 1.0
        setattr(self, self._TYPES, list(self._DEFAULT_TYPES))
        # Provenance (set by the trainer before save(); recorded in metadata -- N5).
        self.shipped_variant: str | None = None
        self.provider_list: list | None = None
        # The commit the weights were trained at (clean tree via require_clean_tree), so a retrain re-stamps it
        # (ADR-054 c487c49; ADR-106).
        self.training_commit: str | None = None
        # The stoppage rule and the per-provider stoppage sources of the training frames (ADR-130). Written into
        # metadata.json only when set, so a re-save of an older bundle stays byte-identical.
        self.stoppage_provenance: dict | None = None

    def _chirality(self) -> dict:
        """The behavioral chirality fingerprint of this model (ADR-037)."""
        raise NotImplementedError

    def _contract(self) -> dict:
        """The feature contract of this model's feature set (ADR-050)."""
        raise NotImplementedError

    @classmethod
    def _variants(cls) -> tuple[dict, Path, dict[str, str]]:
        """The memo of loaded variants, the folder of the bundled weights, and the Hub repository of each variant."""
        raise NotImplementedError

    def fit(
        self: _Model,
        features: pd.DataFrame,
        labels: pd.Series,
        *,
        carrier_params: dict | None = None,
        horizon_seconds: float = 1.0,
    ) -> _Model:
        """Fit the classifier. Records ``carrier_params`` into the model (R3).

        Examples
        --------
        >>> # XShotOccurrenceModel().fit(X, y)
        """
        import xgboost as xgb
        from xgboost.sklearn import XGBClassifier

        if int(xgb.__version__.split(".")[0]) < 2:
            raise RuntimeError(f"{self._NAME} requires xgboost>=2.0 (calibrated base_score / intercept estimation).")
        self.carrier_params = dict(carrier_params) if carrier_params else dict(DEFAULT_CARRIER_PARAMS)
        self.horizon_seconds = horizon_seconds
        params = dict(self._params)
        # N4: anchor calibration to the train positive rate explicitly so the M2 "log-loss keeps
        # the probability calibrated without scale_pos_weight" claim does not silently depend on
        # xgboost's auto-intercept behaviour surviving a future pin move.
        params["base_score"] = float(np.asarray(labels, dtype=float).mean())
        clf = XGBClassifier(**params)
        clf.fit(features.to_numpy(dtype=float), np.asarray(labels, dtype=int))
        booster = clf.get_booster()
        booster.feature_names = list(features.columns)
        self._booster = booster
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return the probability per row, shape (n,).

        Examples
        --------
        >>> # p = model.predict_proba(X)
        """
        if self._booster is None:
            raise RuntimeError("Model not fitted/loaded.")
        import xgboost as xgb

        dm = xgb.DMatrix(features.to_numpy(dtype=float), feature_names=list(features.columns))
        return np.asarray(self._booster.predict(dm), dtype=float)

    def save(self, path: Path) -> None:
        """Serialize to booster JSON + metadata.json + SHA256SUMS (no pickle).

        Examples
        --------
        >>> # model.save(Path("models/xshot_occurrence_v1"))
        """
        if self._booster is None:
            raise RuntimeError("Model not fitted.")
        import platform

        import xgboost as xgb

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._booster.save_model(str(path / "model.json"))
        metadata = {
            "feature_names": self._FEATURE_NAMES[self.feature_set],  # of the variant: the booster has these columns
            "feature_set": self.feature_set,
            "horizon_seconds": self.horizon_seconds,
            self._TYPES: getattr(self, self._TYPES),
            "carrier_params": self.carrier_params,
            "params": self._params,
            "version": "1.0.0",
            # Coordinate/units template + reproducibility (PR-S80 §6 / M4, L2, N5).
            "pitch_length": _geo.PITCH_LENGTH,
            "pitch_width": _geo.PITCH_WIDTH,
            "geometry_version": _geo.GEOMETRY_VERSION,
            "xgboost_version": xgb.__version__,
            "training_platform": platform.platform(),
            "shipped_variant": self.shipped_variant,
            "provider_list": self.provider_list,
            "chirality": self._chirality(),
            "feature_contract": self._contract(),
            # LAST, matching the bundled artifacts' key order (the ADR-054 c487c49 hand-patch
            # appended it) so a re-save stays byte-identical (test_weights_bundle_golden).
            "training_commit": self.training_commit,
        }
        if self.stoppage_provenance is not None:
            metadata["stoppage_provenance"] = self.stoppage_provenance
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2), newline="\n")
        write_sums(path, ["model.json", "metadata.json"])

    @classmethod
    def load(cls: type[_Model], path: Path, *, legacy_override: bool = False) -> _Model:
        """Load from a local directory, verifying SHA-256. Requires xgboost.

        A behavioral chirality fingerprint is enforced (ADR-037 § 9, TF-19 PR-2): a
        pre-PR-2 artifact with no fingerprint is REFUSED unless ``legacy_override=True``
        (which warns), and an output/probe-frame mismatch raises. See ``_chirality``.

        Examples
        --------
        >>> # model = XShotOccurrenceModel.load(Path("models/xshot_occurrence_v1"))
        """
        path = Path(path)
        verify_sums(path, IntegrityError)
        meta = json.loads((path / "metadata.json").read_text())
        # A geometry_version change at identical dims is the translation-invariant case (e.g. the TF-38 origin
        # shift) -> warn only (a warnings.warn is invisible in a swallowed-stdout Spark/batch serve, so we never
        # rely on it for the case that skews the features).
        require_same_pitch(meta, IntegrityError)
        rec_geo = meta.get("geometry_version")
        if rec_geo is not None and rec_geo != _geo.GEOMETRY_VERSION:
            warnings.warn(
                f"geometry_version mismatch (model={rec_geo}, library={_geo.GEOMETRY_VERSION}) at "
                "identical pitch dimensions -- treated as translation-invariant. Verify if a "
                "non-translation coordinate change occurred.",
                stacklevel=2,
            )
        model = cls(feature_set=meta.get("feature_set", "faithful"), params=meta.get("params"))
        model.carrier_params = meta.get("carrier_params", dict(DEFAULT_CARRIER_PARAMS))
        model.horizon_seconds = meta.get("horizon_seconds", 1.0)
        setattr(model, cls._TYPES, meta.get(cls._TYPES, list(cls._DEFAULT_TYPES)))
        for key in ("shipped_variant", "provider_list", "training_commit", "stoppage_provenance"):
            setattr(model, key, meta.get(key))
        model._booster = load_xgb_booster_base_score_safe(path / "model.json")

        from silly_kicks.tracking._chirality import verify_chirality
        from silly_kicks.tracking._feature_contract import verify_feature_contract

        verify_chirality(
            model._chirality(), meta.get("chirality"), legacy_override=legacy_override, model_name=cls._NAME
        )
        verify_feature_contract(
            model._contract(),
            meta.get("feature_contract"),
            legacy_override=legacy_override,
            model_name=cls._NAME,
            error_cls=IntegrityError,
        )
        return model

    @classmethod
    def from_variant(cls: type[_Model], variant: str = "default") -> _Model:
        """Load a bundled variant by name; the ``"sc_extended"`` names come from the Hub.

        A bundled variant is SHA-256 verified on first load, then cached: an immutable, inference-only instance is
        safe to share across calls (P3: avoids reloading + re-verifying per call on the default-xfns serve path).

        Examples
        --------
        >>> # XShotOccurrenceModel.from_variant("default")
        """
        cache, root, hub_repos = cls._variants()
        variant = cls._ALIASES.get(variant, variant)
        if variant in cache:
            return cache[variant]
        if (root / variant / "SHA256SUMS").exists():
            model = cls.load(root / variant)
        elif variant in hub_repos:
            model = cls.from_hub(hub_repos[variant])
        else:
            raise FileNotFoundError(
                f"No bundled {cls._NAME} weights for variant {variant!r} at {root / variant}. The bundled models are "
                '"default" and, for frames without speed, "position_only"; from_hub(repo_id) loads a repository.'
            )
        cache[variant] = model
        return model

    @classmethod
    def from_hub(cls: type[_Model], repo_id: str, *, revision: str | None = None) -> _Model:
        """Download published weights from HuggingFace Hub and load.

        Requires ``pip install silly-kicks[xshot]`` or ``silly-kicks[xcross]``.

        A repository of :data:`silly_kicks._hub_revisions.HUB_REVISIONS` is read at the commit that this release was
        tested with; ``revision`` reads another commit, branch or tag.

        Examples
        --------
        >>> # model = XShotOccurrenceModel.from_hub("my-org/my-xshot-fit")
        """
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError:
            raise ImportError(f"{cls._NAME} Hub weights require: pip install silly-kicks[{cls._EXTRA}]") from None
        from silly_kicks._hub_revisions import revision_for

        return cls.load(Path(snapshot_download(repo_id=repo_id, revision=revision_for(repo_id, revision))))

    @classmethod
    def _for_frames(cls: type[_Model], frames: pd.DataFrame, model: _Model | str | None) -> tuple[_Model | None, str]:
        """Layer B: resolve ``(model, variant_key)`` for a frame set (velocity-keyed auto-select).

        - explicit override (instance/str) -> that model, ``variant_key="custom"`` (V1: the closed
          vocabulary is ``{default, position_only, custom}`` -- do NOT read ``shipped_variant``).
        - else ``key = variant_key_for_velocity(frames)``; ``from_variant(key)`` -> ``(model, key)``.
        - declared-unavailable but NO bundled ``position_only`` variant -> ``(None, "position_only")`` +
          warn: fall back to NaN, NEVER to the default (the default velocity model is invalid on
          velocity-less frames -- the load-bearing asymmetry with the completion template).

        A ``None`` model signals the caller to emit NaN. The ADR-054 undeclared-missing-velocity RAISE and
        the mixed-availability RAISE live at the compute seam, not here.
        """
        if isinstance(model, cls):
            return model, "custom"
        if isinstance(model, str):
            return cls.from_variant(model or "default"), "custom"
        if model is not None:
            raise TypeError(f"Unsupported model type: {type(model)!r}")
        key = variant_key_for_velocity(frames)
        try:
            return cls.from_variant(key), key
        except FileNotFoundError:
            if key != "position_only":
                raise
            warnings.warn(
                f"No bundled {cls._NAME} 'position_only' variant; velocity-less frames yield NaN "
                "(train + bundle it, or pass an explicit model=).",
                UserWarning,
                stacklevel=2,
            )
            return None, key


def _needed_row_missing(frame_data: pd.DataFrame, *, gk_team_id: object, needs_ball_velocity: bool) -> bool:
    """True when a row that the frame-level xShot/xCross features read is missing (ADR-143).

    The features read the ball, every player (nearest defenders and attackers, the open-goal shadows, the box
    counts) and the defending keeper. So the frame is incomplete when any row has no position, when there is no
    ball row, or when there is no defending keeper row. An incomplete frame is skipped, so its probability is NaN:
    the booster's missing-value branch would give a number made without the row (pass 3: a blank keeper changed 7
    of 33 xShot and 33 of 33 xCross values), and for the keeper features that branch was learned from no fit row.

    A velocity model reads the ball's velocity (xShot ``speed``, xCross ``ball_speed``), so with
    ``needs_ball_velocity`` a ball row with a position and no velocity also makes the frame incomplete (the owner's
    decision of 2026-12-13: a result that needs a velocity is missing when it is missing). The ``position_only``
    variant reads no velocity, so its caller passes False. A frame whose rows are all present but whose feature is NaN
    for another reason (for example a ball on or behind the goal line, where ``openGoal`` is not defined) is not
    incomplete and keeps the booster's value.

    It runs once per frame-group, so it reads column arrays and builds no sub-frame.
    """
    if not (
        np.isfinite(frame_data["x"].to_numpy(dtype=float)).all()
        and np.isfinite(frame_data["y"].to_numpy(dtype=float)).all()
    ):
        return True
    is_ball = _flag(frame_data["is_ball"]).to_numpy(dtype=bool)
    if not is_ball.any():
        return True
    if needs_ball_velocity:
        if "vx" not in frame_data.columns or "vy" not in frame_data.columns:
            return True
        if not (
            np.isfinite(frame_data["vx"].to_numpy(dtype=float)[is_ball]).all()
            and np.isfinite(frame_data["vy"].to_numpy(dtype=float)[is_ball]).all()
        ):
            return True
    keeper_rows = np.flatnonzero(_flag(frame_data["is_goalkeeper"]).to_numpy(dtype=bool) & ~is_ball)
    return not bool(ids_match(frame_data["team_id"].iloc[keeper_rows], gk_team_id).any())


def _player_row_without_position(frame_data: pd.DataFrame) -> bool:
    """True when a player row (not the ball) has no position (ADR-143 point 7).

    Such a frame has no carrier, so no team in possession: at the possession skip it is counted as incomplete. A
    frame with no possession for another reason (no ball row, a ball with no position or no velocity, no player near
    the ball) is not counted there; those are no possession, as before. It reads a missing position as the carrier
    reads it (:func:`silly_kicks._missing.missing_rows`), so the count names exactly the frames that lose a carrier.
    The readings differ on an infinite value: here it is a value, as the carrier reads it, while
    :func:`_needed_row_missing` (a frame with possession) reads it as missing; no provider gives one.
    """
    is_ball = _flag(frame_data["is_ball"]).to_numpy(dtype=bool)
    return bool(missing_rows(frame_data[~is_ball], "x", "y").any())


def _warn_incomplete_frames(model_name: str, n_skipped: int, n_groups: int) -> None:
    """One warning line for the incomplete frames that were skipped (their probability is NaN).

    A frame counts when :func:`_needed_row_missing` names it, or, at the possession skip, when
    :func:`_player_row_without_position` names it (ADR-143 point 7).

    It names the caller's first line outside the library, from ``compute_*`` and from ``add_*`` alike.
    """
    if n_skipped:
        warnings.warn(
            f"{model_name}: {n_skipped}/{n_groups} frame-groups not scored (NaN): a row the features need has no "
            "position, the ball has no velocity (velocity model), the frame has no ball row or no defending "
            "keeper row (ADR-143), or the score is not known (a goal with no time).",
            stacklevel=_outside_stacklevel(),
        )


def score_frames(
    frames: pd.DataFrame,
    column: str,
    model_class: type[TwoArmModel],
    model: Any,
    link_frame_ids: set[int] | None,
    features_of: Callable[..., pd.DataFrame | None],
    *,
    prepare: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    warn_goal_gap: bool = False,
) -> pd.DataFrame:
    """``frames`` with ``column``: the probability of the team in possession at each frame; the ``compute_*`` body.

    ``features_of(rows, feature_set, game_id, period_id, team, defending_team=, goal_x=)`` gives the feature row of one
    frame, or ``None`` for a frame that a missing value leaves with no score. ``prepare`` changes the frames once,
    after the team in possession is known. ``warn_goal_gap`` warns when more than 5% of the frames have no goal end.
    """
    out = frames.copy()
    out[column] = np.nan

    # VELOCITY-AVAILABILITY CONTRACT (ADR-054) + velocity-keyed auto-select, at the SHARED seam. All
    # public entry points of both models reach scoring through here.
    #
    # MIXED availability (some-but-not-all rows declare velocity unavailable) is a caller error: it
    # would otherwise resolve to the default velocity model and fabricate a NaN speed on the marked rows
    # (M3). Raise BEFORE the other prongs.
    if velocity_availability_is_mixed(frames):
        raise ValueError(
            f"compute_{column}: mixed velocity-availability -- some rows declare "
            f"speed_source={SPEED_SOURCE_UNAVAILABLE!r} and some do not. Pass a single-availability "
            "frame set (all freeze-frame, or all velocity-bearing)."
        )
    # UNDECLARED missing vx/vy (NOT the declared freeze-frame shape): the "forgot derive_velocities()"
    # case. Fail loud (ADR-054 prong, preserved) -- declared-unavailable frames proceed to the
    # resolver below and get the position-only variant.
    if not velocity_unavailable_by_design(frames) and len(frames) and not {"vx", "vy"} <= set(frames.columns):
        raise ValueError(
            f"compute_{column} requires vx/vy on frames (call derive_velocities() first), or "
            f"declare speed_source {SPEED_SOURCE_UNAVAILABLE!r}. See the velocity-availability contract."
        )
    # Layer B: override -> "custom"; declared-unavailable -> position_only (or NaN if unbundled, NEVER
    # the default velocity model); else default. No provenance column here (the byte-identical constraint for
    # velocity-bearing direct callers); `_add_scores` adds it from the same key.
    m, _variant = model_class._for_frames(frames, model)
    if m is None:
        return out  # declared-unavailable but no bundled position_only variant -> honest NaN

    # N-A: carrier inference + possession MUST run on the FULL contiguous frames.
    # infer_ball_carrier has a CROSS-FRAME dependency (gamma hysteresis carries the
    # incumbent carrier across consecutive frames within a (game, period) segment).
    # Running it on the scattered link_frame_ids subset would yield a different
    # carrier -> different team_in_possession, AND diverge from the trainer (which
    # runs it on full frames) -> train/serve skew (R3). So: carrier on full frames;
    # restrict ONLY the per-frame extract + batched predict (the expensive part).
    poss = derive_team_in_possession(frames, infer_ball_carrier(frames, **m.carrier_params))
    if prepare is not None:
        poss = prepare(poss)
    goal_map = resolve_defended_goals(frames)

    # Pass 1: build ONE feature row per target frame (extraction stays per-frame;
    # the XGBoost predict must NOT be --- P1). Restrict to link_frame_ids HERE.
    feat_rows: list[pd.DataFrame] = []
    keys: list[tuple] = []  # (gid, pid, frame_id, team_in_possession)
    n_groups = 0
    n_skipped_goal = 0  # N1: count frames dropped for a missing goal map entry
    n_skipped_incomplete = 0  # ADR-143: frames with a needed row missing
    # The links and the frames compare by canonical value: any spelling of a frame id meets its frame (ADR-019).
    linked = None if link_frame_ids is None else id_set(link_frame_ids)
    for (gid, pid, frame_id), grp in poss.groupby(["game_id", "period_id", "frame_id"], dropna=False):
        if linked is not None and canonical_id(frame_id) not in linked:
            continue
        n_groups += 1
        tip = grp["team_in_possession"].iloc[0]
        if pd.isna(tip):
            # A player row with no position gives the frame no carrier, so no possession (ADR-143 point 7): that
            # frame is counted as incomplete here, before the possession skip. Any other frame with no possession
            # is not counted.
            if _player_row_without_position(grp):
                n_skipped_incomplete += 1
            continue
        # Defending team = a non-ball team that is NOT in possession. Exclude the
        # ball row (sentinel team_id) so it is never mistaken for a defending team.
        teams = [t for t in grp.loc[~_flag(grp["is_ball"]), "team_id"].dropna().unique() if t != tip]
        if not teams:
            continue
        goal_x = goal_map.get(gid, pid, teams[0], allow_guess=True)
        if goal_x is None:
            n_skipped_goal += 1
            continue
        row = None
        if not _needed_row_missing(grp, gk_team_id=teams[0], needs_ball_velocity=m.feature_set != "position_only"):
            row = features_of(grp, m.feature_set, gid, pid, tip, defending_team=teams[0], goal_x=goal_x)
        if row is None:
            n_skipped_incomplete += 1  # NaN probability, never the booster's missing branch (ADR-143)
            continue
        feat_rows.append(row)
        keys.append((gid, pid, frame_id, tip))

    # N1: surface coverage loss rather than dropping silently.
    if warn_goal_gap and n_skipped_goal and n_skipped_goal / n_groups > 0.05:
        warnings.warn(
            f"{column}: {n_skipped_goal}/{n_groups} frame-groups skipped "
            f"(no defended-goal resolution); possible GK-identification gap.",
            stacklevel=3,
        )
    _warn_incomplete_frames(column, n_skipped_incomplete, n_groups)

    if not feat_rows:
        return out

    # Pass 2: ONE batched predict over the stacked matrix, scatter back.
    key_df = pd.DataFrame(keys, columns=["game_id", "period_id", "frame_id", "team_id"])
    key_df["__p"] = m.predict_proba(pd.concat(feat_rows, ignore_index=True))
    # N-B: join on TEMPORARY canonical id keys so we never mutate out["game_id"]/["team_id"]
    # dtypes (preserve the TRACKING_FRAMES schema --- "add one column, change nothing else").
    # canonical_id_series (ADR-019), never a raw .astype(str): a frame with no carrier makes
    # team_in_possession float64 (ADR-143 point 7), and "2.0" never meets "2", which made every
    # frame of the call NaN.
    for table in (out, key_df):
        table["__gid"] = canonical_id_series(table["game_id"])
        table["__tid"] = canonical_id_series(table["team_id"])
    key_df = key_df.drop(columns=["game_id", "team_id"])
    out = out.merge(key_df, on=["__gid", "period_id", "frame_id", "__tid"], how="left")
    out[column] = out["__p"]
    return out.drop(columns=["__p", "__gid", "__tid"])


def _linked_frame_ids(pointers: pd.DataFrame) -> set[int] | None:
    if "frame_id" not in pointers.columns:
        return None
    return {int(f) for f in pointers["frame_id"].dropna().astype(int).tolist()}


def _add_scores(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    column: str,
    compute: Callable[[set[int] | None], pd.DataFrame],
    *,
    model: Any,
    links: pd.DataFrame | None,
) -> pd.DataFrame:
    """``actions`` with ``column`` at the linked frame of each action, and ``<column>_variant``; the ``add_*`` body.

    ``compute(link_frame_ids)`` scores the frames. It gets the ORIGINAL ``model``: a resolved instance would read as a
    "custom" override and bypass the velocity-keyed auto-select. Frames that hold scores already are read as they are.
    """
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    pointers = links if links is not None else link_actions_to_frames(actions, frames)[0]
    scored = frames
    if column not in frames.columns or not frames[column].notna().any():
        scored = compute(_linked_frame_ids(pointers))

    # Map each action to the score at its linked frame + its own team.
    merge_keys = ["game_id", "period_id", "frame_id", "team_id"]
    xcol = scored[scored[column].notna()][[*merge_keys, column]].copy()
    # each pointer reads its action's game, period, and team BY POSITION (spec 2026-11-08
    # tracking-batch section 4.9 W9.4), never by action_id
    linked = pointers_with_action_columns(actions, pointers, ["game_id", "period_id", "team_id"])
    # P2: align BOTH game_id AND team_id dtypes (provider asymmetry: int64 vs object) through align_join_keys, NOT a
    # raw .astype(str): an int64 1 gives "1" and a float64 1.0 gives "1.0", which emptied this merge (ADR-019).
    linked, xcol = align_join_keys(linked, xcol, merge_keys)
    merged = linked.merge(xcol, on=merge_keys, how="left")
    deduped = merged.drop_duplicates(subset=["action_row"], keep="first")
    out = append_columns_by_action_row(actions.copy(), deduped.set_index("action_row")[[column]])
    # Provenance (closed set {default, position_only, custom}, ADR/D5): which variant auto-select
    # served. The xfns/VAEP path stays numeric, so no string column leaks into a feature matrix.
    out[f"{column}_variant"] = "custom" if model is not None else variant_key_for_velocity(frames)
    return out


def _score_xfns(column: str, compute: Callable[..., pd.DataFrame], add: Callable[..., pd.DataFrame], **kwargs) -> list:
    """The frame-aware transformer that emits ``<column>_a0/_a1/_a2`` with one ``compute`` for the three slots."""
    cols = [f"{column}_a{i}" for i in range(3)]

    def _transformer(states, frames):
        out = pd.DataFrame(index=states[0].index)
        if frames is None:
            for c in cols:
                out[c] = np.nan
            return out
        pointers = [link_actions_to_frames(slot, frames)[0] for slot in states[:3]]
        link_frame_ids = set().union(*(_linked_frame_ids(ptr) or () for ptr in pointers))
        scored = compute(frames, link_frame_ids=link_frame_ids, **kwargs)
        for c, slot, ptr in zip(cols, states[:3], pointers, strict=False):
            enriched = add(slot, scored, links=ptr, **kwargs)
            out[c] = enriched[column].to_numpy() if column in enriched else np.nan
        return out

    _transformer._frame_aware = True  # type: ignore[attr-defined]
    _transformer.__name__ = f"{column}_xfn"
    return [_transformer]
