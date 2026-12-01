"""The xG model: a logistic or a boosted classifier over one variant's features, and its parameters-only, pickle-free
artifact (the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md, sections 5.1 and 5.3).

No weights ship: there is no default model, no ``from_variant`` and no ``from_hub``. The trainer fits a model, saves it
to its private campaign bucket, and a run that uses it declares the artifact. The logistic form serves in pure numpy;
the boosted form needs the optional ``xgboost`` extra (imported inside its functions only). ``load`` verifies the
``SHA256SUMS`` digests, the feature contract and the served-prediction (chirality) fingerprint, and fails closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.xg._config import XGConfig
from silly_kicks.xg._features import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES

#: The model forms: a logistic regression (pure-numpy serve) or a gradient-boosted classifier (XGBoost).
XG_FORMS = ("logistic", "boosted")

_VARIANT_FEATURES = {"geometric": XG_GEOMETRIC_FEATURES, "shot_context": XG_CONTEXT_FEATURES}

#: The boosted form's hyper-parameters, recorded in its artifact (deterministic: one thread, a fixed seed).
BOOSTED_PARAMS = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "random_state": 0,
    "n_jobs": 1,
}

#: The logistic form's inverse regularization: near unregularized, as the measured prototype of spec section 4.
LOGISTIC_C = 1e6

_EXTRA_MESSAGE = "the boosted xG form needs the optional xgboost extra: pip install 'silly-kicks[xgboost]'"

# A fixed probe of feature rows per variant: the stored predictions are recomputed at load, so a parameter corruption
# (or a mis-served model) fails closed. Rounded on write so the artifact bytes are the same on every platform.
_PROBE_GEOMETRIC = [[11.0, 0.642, 7.06, 0.0, 0.0], [25.0, 0.25, 6.25, 1.0, 0.0], [20.0, 0.3, 6.0, 0.0, 1.0]]
_PROBE_SCENE = [[1.0, 0.5, 0.8, 1.0, 5.0], [3.0, 2.0, 1.0, 0.0, 30.0], [0.5, 0.0, 0.4, 3.0, 1.5]]
_PROBE_DECIMALS = 12
_PROBE_ATOL = 1e-9
_CONTRACT_ATOL = 1e-9


class IntegrityError(RuntimeError):
    """An xG artifact failed a load-time check: a ``SHA256SUMS`` digest, the feature contract or the chirality
    fingerprint (each fails closed), or an unfitted model was served or saved.

    Examples
    --------
    A tampered artifact is refused, never served::

        from silly_kicks.xg._model import IntegrityError, XGModel
        try:
            model = XGModel.load("runs/xg/geometric")
        except IntegrityError:
            model = None  # refit, or fetch the artifact again
    """


def _probe(variant: str) -> np.ndarray:
    rows = (
        _PROBE_GEOMETRIC
        if variant == "geometric"
        else [g + s for g, s in zip(_PROBE_GEOMETRIC, _PROBE_SCENE, strict=True)]
    )
    return np.asarray(rows, dtype=np.float64)


def _contract(feature_names: tuple[str, ...]) -> dict:
    cfg = XGConfig()
    return {
        "feature_names": list(feature_names),
        "constants": {
            "cone_half_width_m": cfg.cone_half_width_m,
            "nearest_defender_cap_m": cfg.nearest_defender_cap_m,
            "field_length": spadlconfig.field_length,
            "field_width": spadlconfig.field_width,
        },
    }


def _fit_logistic(matrix: np.ndarray, y: np.ndarray) -> dict:
    """A standardized logistic regression; scikit-learn is imported here only (the serve path is pure numpy)."""
    from sklearn.linear_model import LogisticRegression

    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    fit = LogisticRegression(C=LOGISTIC_C, max_iter=5000).fit((matrix - mean) / scale, y)
    return {
        "coef": [float(c) for c in fit.coef_[0]],
        "intercept": float(fit.intercept_[0]),
        "mean": [float(m) for m in mean],
        "scale": [float(s) for s in scale],
    }


def _xgboost():
    try:
        import xgboost
    except ImportError as exc:
        raise ImportError(_EXTRA_MESSAGE) from exc
    return xgboost


class XGModel:
    """An xG classifier of one variant (``geometric`` or ``shot_context``) and one form (``logistic`` or ``boosted``).

    ``penalty_rate`` is the penalty conversion rate of the fit data, a declared constant of the artifact (not a model
    input): :func:`~silly_kicks.xg.compute_xg` gives it to every penalty.

    Examples
    --------
    .. code-block:: python

        model = XGModel("geometric").fit(features, goals, form="logistic")
        model.penalty_rate = 0.76
        model.save("runs/xg")
        served = XGModel.load("runs/xg")
    """

    def __init__(
        self,
        variant: str,
        form: str = "logistic",
        params: dict | None = None,
        penalty_rate: float | None = None,
        feature_names: tuple[str, ...] | None = None,
    ) -> None:
        if variant not in _VARIANT_FEATURES:
            raise ValueError(f"unknown xG variant {variant!r}; expected one of {tuple(_VARIANT_FEATURES)}")
        if form not in XG_FORMS:
            raise ValueError(f"unknown xG form {form!r}; expected one of {XG_FORMS}")
        self.variant = variant
        self.form = form
        self.params = params
        self.penalty_rate = penalty_rate
        self.feature_names = tuple(feature_names) if feature_names is not None else _VARIANT_FEATURES[variant]
        self._booster = None
        self._booster_raw: bytes | None = None

    def _matrix(self, features: pd.DataFrame) -> np.ndarray:
        return features[list(self.feature_names)].to_numpy(dtype=np.float64)

    def fit(self, features: pd.DataFrame, goals, *, form: str = "logistic") -> XGModel:
        """Fit on ``features`` (the variant's feature columns) and ``goals`` (0/1); rows with a NaN feature are left
        out. Returns the model.

        Examples
        --------
        Fit the geometric variant on a feature table of shots and their outcomes::

            model = XGModel("geometric").fit(features, goals, form="logistic")
        """
        if form not in XG_FORMS:
            raise ValueError(f"unknown xG form {form!r}; expected one of {XG_FORMS}")
        matrix = self._matrix(features)
        y = np.asarray(goals, dtype=np.int64)
        keep = np.isfinite(matrix).all(axis=1)
        matrix, y = matrix[keep], y[keep]
        self.form = form
        if form == "logistic":
            self.params = _fit_logistic(matrix, y)
            return self
        xgb = _xgboost()
        clf = xgb.XGBClassifier(**BOOSTED_PARAMS, objective="binary:logistic", eval_metric="logloss")
        clf.fit(matrix, y)
        self._booster_raw = bytes(clf.get_booster().save_raw("json"))
        booster = xgb.Booster()
        booster.load_model(bytearray(self._booster_raw))
        self._booster = booster
        self.params = {"booster": "booster.json", "hyper_parameters": dict(BOOSTED_PARAMS)}
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """P(goal) per row of ``features``; NaN where a feature is NaN (never a fabricated probability).

        Examples
        --------
        Score a feature table with a model your run fitted::

            p = model.predict_proba(features)  # np.ndarray, one value per row
        """
        return self._predict(self._matrix(features))

    def _predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.params is None:
            raise IntegrityError("the xG model is not fitted")
        out = np.full(len(matrix), np.nan)
        keep = np.isfinite(matrix).all(axis=1)
        if not keep.any():
            return out
        if self.form == "logistic":
            p = self.params
            z = p["intercept"] + ((matrix[keep] - np.asarray(p["mean"])) / np.asarray(p["scale"])) @ np.asarray(
                p["coef"]
            )
            out[keep] = 1.0 / (1.0 + np.exp(-z))
            return out
        xgb = _xgboost()
        if self._booster is None:
            raise IntegrityError("the boosted xG model carries no booster")
        out[keep] = self._booster.predict(xgb.DMatrix(matrix[keep]))
        return out

    def _chirality(self) -> dict:
        probe = _probe(self.variant)
        return {
            "probe_input": probe.tolist(),
            "probe_prediction": np.round(self._predict(probe), _PROBE_DECIMALS).tolist(),
        }

    def save(self, path: Path | str) -> None:
        """Write ``model.json`` (and ``booster.json`` for the boosted form) and ``SHA256SUMS``, ``\\n`` line ends.

        Examples
        --------
        Keep the fitted model in the run's store (no weights ship with the library)::

            model.save("runs/xg/geometric")
        """
        if self.params is None:
            raise IntegrityError("the xG model is not fitted; nothing to save")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant": self.variant,
            "form": self.form,
            "feature_names": list(self.feature_names),
            "params": self.params,
            "penalty_rate": self.penalty_rate,
            "feature_contract": _contract(self.feature_names),
            "chirality": self._chirality(),
        }
        files = {"model.json": (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")}
        if self.form == "boosted":
            if self._booster_raw is None:
                raise IntegrityError("the boosted xG model carries no booster; nothing to save")
            files["booster.json"] = self._booster_raw
        for name, body in files.items():
            (path / name).write_bytes(body)
        sums = "".join(f"{hashlib.sha256(body).hexdigest()}  {name}\n" for name, body in files.items())
        (path / "SHA256SUMS").write_bytes(sums.encode("utf-8"))

    @classmethod
    def load(cls, path: Path | str) -> XGModel:
        """Load an artifact directory and verify it, failing closed: the ``SHA256SUMS`` digests, then the feature
        contract, then the chirality fingerprint (each a raise of :class:`IntegrityError`).

        Examples
        --------
        Read back a model your own run saved::

            model = XGModel.load("runs/xg/geometric")
        """
        path = Path(path)
        listed = {}
        for line in (path / "SHA256SUMS").read_bytes().decode("utf-8").splitlines():
            digest, _, name = line.partition("  ")
            listed[name] = digest
        if "model.json" not in listed:
            raise IntegrityError(f"SHA256SUMS at {path} lists no model.json")
        for name, digest in listed.items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
                raise IntegrityError(f"integrity check failed (SHA mismatch) for {name} at {path}")
        d = json.loads((path / "model.json").read_bytes().decode("utf-8"))
        model = cls(d["variant"], d["form"], d["params"], d["penalty_rate"], tuple(d["feature_names"]))
        model._verify_contract(d.get("feature_contract"))
        if model.form == "boosted":
            if "booster.json" not in listed:
                raise IntegrityError(f"SHA256SUMS at {path} lists no booster.json for a boosted model")
            _xgboost()
            from silly_kicks.tracking._xshot_occurrence import load_xgb_booster_base_score_safe

            model._booster_raw = (path / "booster.json").read_bytes()
            model._booster = load_xgb_booster_base_score_safe(path / "booster.json")
        model._verify_chirality(d.get("chirality"))
        return model

    def _verify_contract(self, stored: dict | None) -> None:
        want = _contract(_VARIANT_FEATURES[self.variant])
        if stored is None:
            raise IntegrityError("the xG artifact carries no feature contract")
        if (
            list(stored.get("feature_names", [])) != want["feature_names"]
            or list(self.feature_names) != want["feature_names"]
        ):
            raise IntegrityError("feature contract mismatch: the stored feature names differ from the current ones")
        for key, value in want["constants"].items():
            got = stored.get("constants", {}).get(key)
            if got is None or not np.isclose(float(got), float(value), atol=_CONTRACT_ATOL, rtol=0.0):
                raise IntegrityError(f"feature contract mismatch: the declared constant {key!r} differs from {value}")

    def _verify_chirality(self, stored: dict | None) -> None:
        if not stored or "probe_input" not in stored or "probe_prediction" not in stored:
            raise IntegrityError("the xG artifact carries no chirality fingerprint")
        recomputed = self._predict(np.asarray(stored["probe_input"], dtype=np.float64))
        if not np.allclose(recomputed, np.asarray(stored["probe_prediction"], float), atol=_PROBE_ATOL, rtol=0.0):
            raise IntegrityError("chirality fingerprint mismatch: the served predictions differ from the stored ones")
