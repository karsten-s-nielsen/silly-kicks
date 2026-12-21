"""The order check of the two link scores: does a higher ``link_quality_score`` mark a link that is more often right?

Usage: python -I -B link_order.py TREE RAW_FOLDER WORK_FOLDER OUT_FOLDER [--workers N] ITEM [ITEM ...]

TREE is the checkout whose library runs. RAW_FOLDER holds the raw files as the pining loader caches them,
``<provider>/<match>/``. Each ITEM is ``<provider>/<match>``. The typed tables and the rows of each match go to
WORK_FOLDER; OUT_FOLDER gets ``link_order.json``, which holds counts, rates and the order check alone.

For each action of each match, both linkers run on the loader's frames: the time linker ``link_actions_to_frames``
(tolerance 0.2 s; its score is ``1 - |dt| / tolerance``) and ``link_actions_to_frames_elastic`` (default parameters,
so the rate of the frames; its score is the match confidence). A link is right when its frame is the truth frame:
for DFL the ``CalculatedFrame`` of the typed events (independent of both linkers), for Gradient Sports and
SkillCorner the frame nearest the action's time, which is the provider's own time (the time linker's own input,
not an independent truth). Two labels: within half a frame of the truth frame, and within 0.2 s of it.

The DFL actions are those of the events-only load, on the event clock. With the frames, the loader's DFL actions hold
the time of their ELASTIC frame (ADR-147), so the time linker would find that same frame again: on the one match
DFL-MAT-J03WMX its score was then 1.0 on 1,337 of 1,375 rows, which gives no order (34 rows on the event clock).

The order check, per provider and linker: the area under the ROC curve of the score against the label, with a 95 %
interval from 2,000 resamples of the matches (seed 0). The order holds when the lower bound is above 0.5. The share
of right links in each fifth of the score. No probability is fitted: the score orders the links, and no more.

Its source: the order check of the link price (``link_rows.py`` and ``lp_fit.py``, off-repo with the author).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE_S = 0.2  # the time linker's tolerance, and the second label
RESAMPLES = 2000
LINKERS = ("time", "elastic")


def _frame_index(frames: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """``{period: (frame ids, frame times)}``, one row per frame, sorted by frame id."""
    fr = frames[["period_id", "frame_id", "time_seconds"]].drop_duplicates(["period_id", "frame_id"])
    out = {}
    for p, g in fr.groupby("period_id"):
        g = g.sort_values("frame_id")
        out[int(p)] = (g["frame_id"].to_numpy(np.int64), g["time_seconds"].to_numpy(float))
    return out


def _frame_time(index, p: int, frame: float) -> float:
    f, t = index[p]
    i = int(np.searchsorted(f, frame))
    return float(t[i]) if i < len(f) and f[i] == frame else np.nan


def _nearest_frame(index, p: int, time: float) -> float:
    f, t = index[p]
    if len(t) == 1:
        return float(f[0])
    j = int(np.clip(np.searchsorted(t, time), 1, len(t) - 1))
    return float(f[j] if abs(t[j] - time) < abs(t[j - 1] - time) else f[j - 1])


def _dfl_truth(paths: dict, actions: pd.DataFrame) -> np.ndarray:
    """The ``CalculatedFrame`` of each action's event, from the typed events; missing where it has none."""
    from silly_kicks.id_compat import canonical_id_series
    from silly_kicks.ingest.dfl import read_dfl_match

    ev = read_dfl_match(paths["metadata"], paths["events"], None).tables["events"]
    ev = ev.select(["event_id", "copy_index", "frame_id"]).to_pandas()
    ev = ev[ev["copy_index"] == 0].drop_duplicates("event_id")
    frame_of = dict(zip(canonical_id_series(ev["event_id"].astype(object)), ev["frame_id"], strict=True))
    keys = pd.Series(canonical_id_series(actions["original_event_id"].astype(object)))
    return pd.to_numeric(keys.map(frame_of), errors="coerce").to_numpy(float)


def match_rows(provider: str, match: str, paths: dict, store: Path) -> pd.DataFrame:
    """One row for each action and linker with a period and a time: the link, its score and its distance in time
    to the truth frame (missing where the action has no truth frame or no link)."""
    from scripts import _loader_pining as loader
    from silly_kicks.tracking.utils import link_actions_to_frames, link_actions_to_frames_elastic

    actions, frames = loader._build_match(provider, match, paths, None, with_velocity=False, store=store)[:2]
    if provider == "idsse":  # the event clock: no linker made these times
        actions = loader._build_match_actions(provider, match, paths)[0]
    actions = actions.reset_index(drop=True)
    index = _frame_index(frames)
    pointers = {
        "time": link_actions_to_frames(actions, frames, TOLERANCE_S, on_low_coverage="ignore")[0],
        "elastic": link_actions_to_frames_elastic(actions, frames, on_low_coverage="ignore")[0],
    }
    truth = _dfl_truth(paths, actions) if provider == "idsse" else None
    rows = []
    for name in LINKERS:
        ptr = pointers[name].set_index("action_row").reindex(range(len(actions)))
        for i in range(len(actions)):
            t, p = actions["time_seconds"].iat[i], actions["period_id"].iat[i]
            if pd.isna(t) or pd.isna(p) or int(p) not in index:
                continue
            p = int(p)
            fid = ptr["frame_id"].iat[i]
            linked = not pd.isna(fid)
            tf = truth[i] if truth is not None else _nearest_frame(index, p, float(t))
            tt = _frame_time(index, p, tf) if np.isfinite(tf) else np.nan
            delta = abs(_frame_time(index, p, float(fid)) - tt) if linked and np.isfinite(tt) else np.nan
            score = float(ptr["link_quality_score"].iat[i]) if linked else np.nan
            rows.append((name, linked, score, bool(np.isfinite(tt)), delta))
    out = pd.DataFrame(rows, columns=["linker", "linked", "score", "labelled", "delta_s"])
    rate = float(pd.to_numeric(frames["frame_rate"], errors="coerce").median())
    return out.assign(half_frame_s=0.5 / rate)


def one_item(args: tuple[str, str, str, str]) -> tuple[str, str]:
    """The rows of one item, written to the work folder; returns the item and an error text ("" on success)."""
    tree, raw, work, item = args
    sys.path.insert(0, tree)
    sys.path.insert(1, str(Path(tree) / "docs" / "research" / "bridge-frames"))
    warnings.simplefilter("ignore")
    from match_files import match_files

    provider, match = item.split("/")
    name = f"{provider}_{match}"
    try:
        paths = match_files(provider, Path(raw) / provider / match)
        rows = match_rows(provider, match, paths, Path(work) / "store" / match)
        rows.assign(provider=provider, match=match).to_parquet(Path(work) / "rows" / f"{name}.parquet", index=False)
    except Exception as e:  # counted in the output, written in the work folder
        (Path(work) / "errors" / f"{name}.txt").write_text(f"{type(e).__name__}: {e}\n", encoding="utf-8")
        return item, type(e).__name__
    return item, ""


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    """The area under the ROC curve of the score ``s`` against the labels ``y`` (ties count half)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_interval(rows: pd.DataFrame, label: str, rng: np.random.Generator) -> list[float] | None:
    """The 95 % interval of the AUC over resamples of the matches."""
    groups = rows["match"].unique()
    by = {g: rows[rows["match"] == g] for g in groups}
    vals = []
    for _ in range(RESAMPLES):
        b = pd.concat([by[g] for g in rng.choice(groups, len(groups), replace=True)])
        a = auc(b[label].to_numpy(), b["score"].to_numpy())
        if a is not None:
            vals.append(a)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)] if vals else None


def order_check(rows: pd.DataFrame) -> dict:
    """The counts and the order check of each provider and linker."""
    rows = rows.assign(
        right_frame=(rows["delta_s"] < rows["half_frame_s"]).astype(float),
        right_02=(rows["delta_s"] <= TOLERANCE_S + 1e-9).astype(float),
    )
    rng = np.random.default_rng(0)
    out = {}
    for (provider, linker), s in rows.groupby(["provider", "linker"], sort=True):
        ok = s[s["labelled"] & s["linked"] & s["delta_s"].notna()]
        res = {
            "matches": int(s["match"].nunique()),
            "rows": len(s),
            "linked": int(s["linked"].sum()),
            "labelled_linked": len(ok),
        }
        for label in ("right_frame", "right_02"):
            y = ok[label].to_numpy()
            r = {"right": int(y.sum()), "rate": round(float(y.mean()), 4) if len(y) else None}
            r["score_distinct"] = int(ok["score"].nunique())
            a = auc(y, ok["score"].to_numpy())
            r["auc"] = None if a is None else round(a, 4)
            r["auc_ci95_by_match"] = auc_interval(ok, label, rng) if a is not None else None
            r["order_holds"] = bool(r["auc_ci95_by_match"] and r["auc_ci95_by_match"][0] > 0.5)
            if ok["score"].nunique() >= 5:
                fifth = pd.qcut(ok["score"].rank(method="first"), 5, labels=False)
                r["right_by_score_fifth"] = [round(float(v), 4) for v in ok.groupby(fifth)[label].mean()]
            res[label] = r
        out[f"{provider}|{linker}"] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("tree", "raw", "work", "out"):
        ap.add_argument(name)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("items", nargs="+")
    a = ap.parse_args()
    for sub in ("rows", "errors", "store"):
        (Path(a.work) / sub).mkdir(parents=True, exist_ok=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        done = list(ex.map(one_item, [(a.tree, a.raw, a.work, item) for item in a.items]))
    good = [item for item, err in done if not err]
    rows = pd.concat(
        [pd.read_parquet(Path(a.work) / "rows" / f"{item.replace('/', '_')}.parquet") for item in good],
        ignore_index=True,
    )
    result = {"items": len(done), "errors": len(done) - len(good), "order": order_check(rows)}
    (Path(a.out) / "link_order.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"items": result["items"], "errors": result["errors"]}))


if __name__ == "__main__":
    main()
