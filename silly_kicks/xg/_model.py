"""The xG model: a logistic regression, and its artifact with no pickle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking._chirality import chirality_fingerprint, verify_chirality
from silly_kicks.tracking._feature_contract import contract_probe_frame, feature_contract, verify_feature_contract
from silly_kicks.tracking._xshot_occurrence import GOAL_WIDTH, IntegrityError
from silly_kicks.typed_ids import require_typed_ids
from silly_kicks.xg._features import FREE_SHOT_M, SET_PIECE_SECONDS, XG_FEATURES, xg_features


class XGModel:
    """The probability that a shot is a goal. The library ships no fitted model: fit one, or load one of your own.

    ``variant`` names the features (:data:`~silly_kicks.xg.XG_FEATURES`): ``"place"``, or ``"players"`` for the place
    and the players around the shot. A penalty has the share of the penalties of the fit that were goals.

    Examples
    --------
    Fit a model on the shots of some matches, and keep it::

        from silly_kicks.spadl import goal_mask
        from silly_kicks.xg import XGModel, xg_features

        rows = pd.concat([xg_features(a).assign(goal=goal_mask(a)) for a in matches])
        XGModel("place").fit(rows, rows["goal"]).save("my_xg")
    """

    def __init__(self, variant: str) -> None:
        self.variant = variant
        self.feature_names = XG_FEATURES[variant]
        self._weights: dict[str, np.ndarray] = {}

    def fit(self, features: pd.DataFrame, goals) -> XGModel:
        """Fit on rows of :func:`~silly_kicks.xg.xg_features` and the mark of their goals, without the rows with a NaN.

        Examples
        --------
        Fit on the shots of some matches::

            model = XGModel("players").fit(rows, rows["goal"])
        """
        from sklearn.linear_model import LogisticRegression

        x, goal = features[list(self.feature_names)].to_numpy(dtype=float), np.asarray(goals, dtype=float)
        penalty = features["is_penalty"].to_numpy(dtype=bool)
        use = np.isfinite(x).all(axis=1) & ~penalty
        mean, scale = x[use].mean(axis=0), x[use].std(axis=0)
        scale[scale == 0] = 1.0
        fit = LogisticRegression(max_iter=1000).fit((x[use] - mean) / scale, goal[use])
        rate = goal[penalty].mean() if penalty.any() else np.nan
        self._weights = {"coef": fit.coef_[0], "intercept": fit.intercept_, "mean": mean, "scale": scale}
        self._weights["penalty_rate"] = np.array([rate])
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return the xG of each row of :func:`~silly_kicks.xg.xg_features`, NaN where a feature is NaN.

        Examples
        --------
        Value the shots of a match::

            xg = model.predict(xg_features(actions, frames))
        """
        w = self._weights
        if not w:
            raise IntegrityError("XGModel: the model has no fit")
        x = features[list(self.feature_names)].to_numpy(dtype=float)
        p = 1 / (1 + np.exp(-(w["intercept"] + (x - w["mean"]) / w["scale"] @ w["coef"])))
        return np.where(features["is_penalty"], w["penalty_rate"], p)

    def _checks(self) -> dict[str, dict]:
        """What the features and the values are on fixed frames, for the comparison in :meth:`load`."""

        def shot(frame: pd.DataFrame) -> pd.DataFrame:
            ball = frame[frame["is_ball"]].iloc[0]
            place = {"start_x": ball["x"], "start_y": ball["y"], "end_x": ball["x"], "end_y": ball["y"]}
            ids = {"type_id": spadlconfig.actiontype_id["shot"], "bodypart_id": spadlconfig.bodypart_id["head"]}
            keys = {k: ball[k] for k in ("game_id", "period_id", "time_seconds")}
            action = pd.DataFrame([{**keys, **place, **ids, "action_id": 0, "team_id": "A", "player_id": "A1"}])
            way = frame["team_id"].map({"A": "ltr", "B": "rtl"})
            players = frame.assign(team_attacking_direction=way, source_provider="probe")
            return xg_features(action, players if self.variant == "players" else None)

        names = list(self.feature_names)
        constants = {"goal_width": GOAL_WIDTH, "set_piece_seconds": SET_PIECE_SECONDS, "free_shot_m": FREE_SHOT_M}
        return {
            "feature_contract": feature_contract(
                lambda: shot(contract_probe_frame())[names].to_numpy(), constants=constants
            ),
            "chirality": chirality_fingerprint(lambda frame: self.predict(shot(frame))),
        }

    def save(self, path: Path | str) -> None:
        """Write ``model.json`` and ``SHA256SUMS`` to the folder ``path``.

        Examples
        --------
        Keep a model that is fit::

            XGModel("place").fit(rows, rows["goal"]).save("my_xg")
        """
        weights = {name: np.asarray(value).tolist() for name, value in self._weights.items()}
        document = {"variant": self.variant, "feature_names": self.feature_names, **weights, **self._checks()}
        body = (json.dumps(document, indent=2) + "\n").encode()
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.json").write_bytes(body)
        (Path(path) / "SHA256SUMS").write_bytes(f"{hashlib.sha256(body).hexdigest()}  model.json\n".encode())

    @classmethod
    def load(cls, path: Path | str) -> XGModel:
        """Read the model of a folder. It refuses a file that changed, and a model whose features the library now
        computes in another way (``IntegrityError``).

        Examples
        --------
        Read a model that was kept::

            model = XGModel.load("my_xg")
        """
        body = (Path(path) / "model.json").read_bytes()
        if (Path(path) / "SHA256SUMS").read_text().split()[0] != hashlib.sha256(body).hexdigest():
            raise IntegrityError(f"XGModel: model.json in {path} does not match SHA256SUMS")
        document = json.loads(body)
        model = cls(document["variant"])
        if tuple(document["feature_names"]) != model.feature_names:
            raise IntegrityError(f"XGModel: the features of {path} are not those of the library")
        names = ("coef", "intercept", "mean", "scale", "penalty_rate")
        model._weights = {name: np.array(document[name], dtype=float) for name in names}
        given: dict = {"legacy_override": False, "model_name": "XGModel", "error_cls": IntegrityError}
        checks = model._checks()
        verify_feature_contract(checks["feature_contract"], document["feature_contract"], **given)
        verify_chirality(checks["chirality"], document["chirality"], **given)
        return model


def out_of_fold_xg(features: pd.DataFrame, goals, game_ids, *, variant: str, n_folds: int = 5) -> np.ndarray:
    """Return the xG of each shot from a model that did not see its match.

    With this the shots of a data set get values with the right level for that data set, and no shot is valued by a
    model that knows its result. The matches are divided into ``n_folds`` groups. The shots of each group get the values
    of a model that is fit on the other groups.

    Args:
        features: The rows of :func:`~silly_kicks.xg.xg_features` of all matches.
        goals: The mark of the goals, one for each row.
        game_ids: The match of each row.
        variant: The features of the model, ``"place"`` or ``"players"``.
        n_folds: The number of groups. With fewer matches, each match is a group.

    Raises:
        ValueError: if the rows are of fewer than 2 matches.

    Examples
    --------
    Value all shots of a season::

        rows["xg"] = out_of_fold_xg(rows, rows["goal"], rows["game_id"], variant="place")
    """
    require_typed_ids("out_of_fold_xg", game_ids=game_ids)
    match = pd.factorize(pd.Series(np.asarray(game_ids)), sort=True)[0]
    if match.max(initial=-1) < 1:
        raise ValueError("out_of_fold_xg needs the shots of at least 2 matches")
    fold, goal, values = match % n_folds, np.asarray(goals, dtype=float), np.full(len(features), np.nan)
    for k in np.unique(fold):
        model = XGModel(variant).fit(features[fold != k], goal[fold != k])
        values[fold == k] = model.predict(features[fold == k])
    return values
