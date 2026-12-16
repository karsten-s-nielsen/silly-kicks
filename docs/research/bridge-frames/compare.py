"""Stage 3 of the bridge check: the differences between two sides of one match, as counts.

Usage: python -I -B compare.py NEW_TREE PROVIDER MATCH SLOT_FOLDER OUT_FILE GROUP [GROUP ...]

It reads SLOT_FOLDER/frames/ (stage 1), SLOT_FOLDER/results/ (stage 2) and SLOT_FOLDER/store.json. It writes one JSON
file with counts and with the commit of NEW_TREE, and with no player and no team. The four sides of stage 2 are:

* ``old``: the library of 4.157.0 on its own frames;
* ``new``: the library with the bridge on the bridged frames;
* ``edits``: the library with the bridge on the frames of 4.157.0;
* ``proof``: the library with the bridge on the bridged frames, with the five truth changes taken out and the rows in
  the order of 4.157.0.

The four comparisons are:

* ``release``, old to new: what a user sees;
* ``edits``, old to edits: what the repaired functions do on frames that did not change;
* ``frames``, edits to new: what the frames do;
* ``proof``, edits to proof. There, a result that differs is a fault, but for what the rules of the bridge write in
  another form: the columns ``COLUMNS_OF_THE_RULES``, the diagnoses ``CHECKS_OF_THE_RULES``, the rows that the typed
  tables do not have, and the counts in a report.
"""

# ruff: noqa: S101, S301 -- a check script; it reads the pickles of stages 1 and 2 only
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from match_files import run_stamp

COMPARISONS = {
    "release": ("old", "new"),
    "edits": ("old", "edits"),
    "frames": ("edits", "new"),
    "proof": ("edits", "proof"),
}
# What rules 10 to 14 of the bridge write in another form, also where the rows are the released ones.
COLUMNS_OF_THE_RULES = {"ball_state", "visibility", "z", "is_goalkeeper_source", "speed", "speed_source"}
# The two diagnoses whose text counts such a value, or the rows that the typed tables do not have.
CHECKS_OF_THE_RULES = {"validate_velocity_regime", "coordinates"}
CORNER_TYPES = (5, 6)  # corner_crossed, corner_short
NOTICED = 1e-3  # a number that moves by less goes to "smaller"


def read(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def text(values) -> np.ndarray:
    """Each value as text, ``None`` where it is missing. 12, 12.0 and "12" give the same text."""

    def one(v):
        if isinstance(v, (list, tuple, set, dict, np.ndarray)):
            return str(np.asarray(v, dtype=object).tolist() if isinstance(v, np.ndarray) else v)
        if pd.isna(v):
            return None
        v = str(v)
        return v[:-2] if v.endswith(".0") else v

    values = pd.Series(values).astype(object)
    known = {v: one(v) for v in values.unique()} if pd.api.types.infer_dtype(values) != "mixed" else None
    return np.array([known.get(v) if known else one(v) for v in values], dtype=object)  # a NaN is not its own key


def is_number(column) -> bool:
    return pd.api.types.is_numeric_dtype(column.dtype) and not pd.api.types.is_bool_dtype(column.dtype)


def column_diff(a: pd.Series, b: pd.Series) -> dict:
    """How one column differs, row for row. An empty dict: each value is equal, to the last bit."""
    if is_number(a) and is_number(b):
        x, y = (c.to_numpy(dtype=float, na_value=np.nan) for c in (a, b))
        gone, came = np.isnan(x), np.isnan(y)
        size = np.abs(x - y)
        other = ~gone & ~came & (x != y)
        out = {
            "another_value": int((other & ~(size <= NOTICED)).sum()),
            "smaller": int((other & (size <= NOTICED)).sum()),
            "largest": float(size[other].max()) if other.any() else 0.0,
            "missing_to_zero": int((gone & (y == 0)).sum()),
        }
    else:
        x, y = text(a), text(b)
        gone, came = (np.array([v is None for v in c], dtype=bool) for c in (x, y))
        out = {"another_value": int((~gone & ~came & (x != y)).sum())}
        if a.name is not None and str(a.name).endswith(("source", "reason", "status", "keep")):
            moves = Counter((str(p), str(q)) for p, q in zip(x, y, strict=True) if p != q)
            out["moves"] = {f"{p} to {q}": n for (p, q), n in sorted(moves.items())}
    out |= {"value_to_missing": int((~gone & came).sum()), "missing_to_value": int((gone & ~came).sum())}
    return {k: v for k, v in out.items() if v}


def row_codes(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """One number for each row, the same number on both sides for the same key. Equal keys are counted."""
    codes = np.zeros(len(a) + len(b), dtype="int64")
    for key in keys:
        u, v = a[key], b[key]
        if u.dtype != v.dtype or isinstance(u.dtype, pd.CategoricalDtype) or u.dtype == object:
            u, v = pd.Series(text(u), dtype=object), pd.Series(text(v), dtype=object)
        column, values = pd.factorize(pd.concat([u, v], ignore_index=True))
        codes = pd.factorize(codes * (len(values) + 1) + column + 1)[0].astype("int64")
    side = np.repeat([0, 1], [len(a), len(b)])
    nth = pd.Series(codes).groupby([side, codes]).cumcount().to_numpy()
    codes = codes * (nth.max(initial=0) + 1) + nth
    return codes[: len(a)], codes[len(a) :]


def table_diff(a: pd.DataFrame, b: pd.DataFrame, keys) -> dict:
    """The rows and the columns that differ between two tables, joined on the key columns that both have."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    keys = [k for k in (keys or []) if k in a and k in b]
    if keys:
        ca, cb = row_codes(a, b, keys)
        place = pd.Index(cb).get_indexer(pd.Index(ca))
        ia, ib = np.flatnonzero(place >= 0), place[place >= 0]
    else:
        ia = ib = np.arange(min(len(a), len(b)))
    out: dict = {"rows": [len(a), len(b)]}
    if len(ia) < max(len(a), len(b)):
        out |= {"rows_only_first": len(a) - len(ia), "rows_only_second": len(b) - len(ia)}
    if one_side := sorted(set(map(str, a.columns)) ^ set(map(str, b.columns))):
        out["columns_on_one_side"] = one_side
    a, b = a.iloc[ia].reset_index(drop=True), b.iloc[ib].reset_index(drop=True)
    changed = {str(c): column_diff(a[c], b[c]) for c in a if c in b and c not in keys}
    out["changed"] = {c: d for c, d in changed.items() if d}
    return out


def differs(diff: dict, *, but: frozenset | set = frozenset()) -> bool:
    """Does this table differ in a row or in a column that is not in ``but``?"""
    rows = diff.get("rows_only_first", 0) + diff.get("rows_only_second", 0)
    return bool(rows or diff.get("columns_on_one_side") or set(diff["changed"]) - set(but))


def function_diff(first: dict, second: dict) -> dict:
    """The differences in what one function gives. Only the tables that differ are in the result."""
    if "error" in first or "error" in second:
        return {"error": [first.get("error", "ran"), second.get("error", "ran")]}
    tables = {}
    for name in first["tables"]:
        diff = table_diff(first["tables"][name], second["tables"][name], first["keys"])
        if differs(diff):
            tables[name] = diff
    x, y = first["report"], second["report"]
    report = {k: [x.get(k), y.get(k)] for k in sorted(set(x) | set(y)) if str(x.get(k)) != str(y.get(k))}
    return {k: v for k, v in (("tables", tables), ("report", report)) if v}


# ---- the frames ------------------------------------------------------------------------------------------------------


def with_names(frames: pd.DataFrame) -> pd.DataFrame:
    """The key of a row: its frame, and its player or the word "ball"."""
    player = frames["player_id"].astype(object).where(~frames["is_ball"].astype(bool), "ball")
    return frames[["period_id", "frame_id"]].assign(who=pd.Series(text(player), index=frames.index, dtype=object))


def rules_of(a: pd.DataFrame, b: pd.DataFrame, provider: str, blank: np.ndarray) -> dict:
    """``{column: rows where a rule of the bridge (ADR-145) explains another value}``, on the rows of both sides."""
    ball = a["is_ball"].to_numpy(dtype=bool)
    gs, sc, dfl = (provider == name for name in ("gradientsports", "skillcorner", "idsse"))
    none_a, none_b = (lambda c: a[c].isna().to_numpy()), (lambda c: b[c].isna().to_numpy())
    word = {c: a[c].astype(object).astype(str).to_numpy() for c in ("ball_state", "is_goalkeeper_source")}
    speed = {c: (sc & none_b(c)) | (gs & none_a(c)) for c in ("speed", "speed_source")}
    if dfl:  # the file has km/h, and the bridge gives m/s
        speed["speed"] = np.isclose(b["speed"].to_numpy(dtype=float) * 3.6, a["speed"].to_numpy(dtype=float), rtol=1e-6)
    return {
        **speed,
        "z": ~ball & gs & (a["z"].to_numpy(dtype=float, na_value=np.nan) == 0.0) & none_b("z"),
        "ball_state": (gs | sc) & (word["ball_state"] == "alive") & none_b("ball_state"),
        "visibility": none_a("visibility") & (gs | (sc & ball)),
        "is_goalkeeper_source": ball & (word["is_goalkeeper_source"] == "native") & none_b("is_goalkeeper_source"),
        "x": ball & blank & none_a("x"),
        "y": ball & blank & none_a("y"),
        "team_attacking_direction": ~ball & blank & none_a("team_attacking_direction"),
    }


def unequal(u: pd.Series, v: pd.Series) -> np.ndarray:
    """The rows on which two columns differ, also in the last bit."""
    n, m = u.isna().to_numpy(), v.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(u.dtype) and pd.api.types.is_numeric_dtype(v.dtype):
        x, y = (c.to_numpy(dtype=float, na_value=np.nan) for c in (u, v))
    else:
        x, y = (c.astype(object).astype(str).to_numpy() for c in (u, v))
    return (n != m) | (~n & ~m & (x != y))


def frame_diff(old: dict, new: dict, provider: str) -> dict:
    """The raw frames and the frames after the preprocess step, row for row. ``ok``: a rule explains each difference."""
    raw, other = old["raw"], new["raw"]
    ka, kb = with_names(raw), with_names(other)
    ca, cb = row_codes(ka, kb, list(ka))
    place = pd.Index(cb).get_indexer(pd.Index(ca))
    ia, ib = np.flatnonzero(place >= 0), place[place >= 0]
    out_a, out_b = raw.iloc[np.flatnonzero(place < 0)], other.iloc[np.setdiff1d(np.arange(len(other)), ib)]
    ball_a, ball_b = out_a["is_ball"].astype(bool), out_b["is_ball"].astype(bool)
    out: dict = {
        "rows": [len(raw), len(other)],
        "rows_of_both": len(ia),
        "new_rows_of_a_ball_with_no_position": int((ball_b & out_b["x"].isna()).sum()),
        "new_rows_of_an_absent_player": int((~ball_b & out_b["x"].isna()).sum()),
        "new_rows_with_a_position": int(out_b["x"].notna().sum()),
        "only_released_player_with_no_position": int((~ball_a & out_a["x"].isna()).sum()),
        "only_released_other": int((ball_a | out_a["x"].notna()).sum()),
    }
    a, b = raw.iloc[ia].reset_index(drop=True), other.iloc[ib].reset_index(drop=True)
    players = raw[~raw["is_ball"].astype(bool)]
    no_position = [q for q, g in players.groupby("period_id", observed=True) if g["x"].isna().all()]
    blank = np.isin(a["period_id"].to_numpy(), no_position)
    rules = rules_of(a, b, provider, blank)
    in_frame = [ka["period_id"].to_numpy()[ia], ka["frame_id"].to_numpy()[ia]]
    places = [pd.Series(i).groupby(in_frame).rank().to_numpy() for i in (ia, ib)]
    out["rows_at_another_place_in_their_frame"] = int(((places[0] != places[1]) & ~blank).sum())
    out |= {"periods_with_no_player_position": [int(q) for q in no_position], "raw": {}, "raw_with_no_rule": {}}
    for c in raw.columns:
        d = unequal(a[c], b[c]) if c != "player_id" else np.zeros(len(a), dtype=bool)
        if d.any():
            out["raw"][c] = int(d.sum())
            if left := int((d & ~rules.get(c, False)).sum()):
                out["raw_with_no_rule"][c] = left
    out["dtypes_that_differ"] = {
        c: [str(raw[c].dtype), str(other[c].dtype)] for c in raw if str(raw[c].dtype) != str(other[c].dtype)
    }
    # After the preprocess step. A track that got a row is another track for the smoother.
    after_a, after_b = old["frames"], new["frames"]
    assert len(after_a) == len(raw), "the preprocess step changed the number of rows"
    assert len(after_b) == len(other), "the preprocess step changed the number of rows"
    track = [ka["period_id"].astype(str) + " " + ka["who"], kb["period_id"].astype(str) + " " + kb["who"]]
    moved = {*track[0].iloc[np.flatnonzero(place < 0)], *track[1].iloc[np.setdiff1d(np.arange(len(other)), ib)]}
    in_moved = track[0].iloc[ia].isin(moved).to_numpy()
    a, b = after_a.iloc[ia].reset_index(drop=True), after_b.iloc[ib].reset_index(drop=True)
    out |= {"after": {}, "after_with_no_rule": {}}
    # The velocity step gives each speed that it writes the label "derived", and a missing speed none.
    follows = text(b["speed_source"]) == np.where(b["speed"].notna(), "derived", None)
    for c in after_a.columns:
        if c not in after_b or (c in raw and c not in ("speed", "speed_source")):
            continue
        d = unequal(a[c], b[c])
        if d.any():
            rule = blank | (in_moved & c.startswith(("accel", "pos_var", "vel_var")))
            rule |= follows & (c == "speed_source")
            out["after"][c] = int(d.sum())
            if left := int((d & ~rule).sum()):
                out["after_with_no_rule"][c] = left
    out["columns_on_one_side"] = sorted(set(after_a.columns) ^ set(after_b.columns))
    faults = ("raw_with_no_rule", "after_with_no_rule", "dtypes_that_differ", "columns_on_one_side")
    counts = ("new_rows_with_a_position", "only_released_other", "rows_at_another_place_in_their_frame")
    out["ok"] = not any(out[k] for k in (*faults, *counts))
    return out


# ---- the corners: what the events say --------------------------------------------------------------------------------


def corner_truth(old: dict, new: dict, actions: pd.DataFrame, frames: pd.DataFrame) -> dict:
    """The first contact of each corner against the events, and the corners whose result changes.

    The events say who touched the ball next: the player and the team of the action after the corner.
    """
    a, b = old["windows"].reset_index(drop=True), new["windows"].reset_index(drop=True)
    n = len(a)
    if not n:
        return {"corners": 0}
    assert n == len(b), "the two sides have other corners"
    assert (a["corner_id"] == b["corner_id"]).all(), "the two sides have other corners"
    order = actions.sort_values(["period_id", "time_seconds", "action_id"], kind="stable").reset_index(drop=True)
    period, at = order["period_id"].to_numpy(), order["time_seconds"].to_numpy(dtype=float)
    corner = order["type_id"].isin(CORNER_TYPES).to_numpy()
    kicks = zip(a["period_id"], a["t_kick"].to_numpy(dtype=float), strict=True)
    following = [np.flatnonzero(corner & (period == q) & (at == t))[0] + 1 for q, t in kicks]
    has_next = np.array([i < len(order) and period[i] == period[i - 1] for i in following])
    following = np.where(has_next, following, 0)
    next_player, next_team = (np.where(has_next, text(order[c])[following], None) for c in ("player_id", "team_id"))
    next_time = np.where(has_next, order["time_seconds"].to_numpy(dtype=float)[following], np.nan)

    def number(table, column):
        return table[column].to_numpy(dtype=float, na_value=np.nan)

    def moved(u, v):
        return (np.isnan(u) != np.isnan(v)) | (np.abs(u - v) > NOTICED)

    def words(column, truth):
        u, v = text(a[column]), text(b[column])
        none = np.array([q is None for q in v])
        return {
            "changed_to_another": int(((u != v) & ~none).sum()),
            "changed_to_missing": int(((u != v) & none).sum()),
            "right": [int(sum(q is not None and q == t for q, t in zip(w, truth, strict=True))) for w in (u, v)],
        }, u != v

    contact, contact_new = number(a, "first_contact_time"), number(b, "first_contact_time")
    target, target_new = number(a, "t_target"), number(b, "t_target")
    time_moved = moved(contact, contact_new)
    nearer = np.abs(contact_new - next_time) - np.abs(contact - next_time)
    player, player_moved = words("winner_player_id", next_player)
    team, team_moved = words("winner_team_id", next_team)
    direct = a["corner_kind"].astype(str).to_numpy() == "direct"
    run_columns = [c for c in old["encoding"] if c.startswith("run_")]
    run, run_new = (side["encoding"][run_columns].to_numpy(dtype=float) for side in (old, new))
    run_moved = moved(run, run_new).any(axis=1)
    rows, rows_new = old["rows"], new["rows"]
    ball = frames[frames["is_ball"].astype(bool) & frames["x"].isna()]
    gaps = {int(q): np.sort(g["time_seconds"].to_numpy(dtype=float)) for q, g in ball.groupby("period_id")}
    windows = zip(a["period_id"].astype(int), number(a, "t_kick"), number(a, "t_outcome"), strict=True)
    in_gap = np.array([np.diff(np.searchsorted(gaps.get(q, np.array([])), [t0, t1]))[0] > 0 for q, t0, t1 in windows])
    changed = time_moved | player_moved | team_moved | moved(target, target_new) | run_moved
    return {
        "corners": n,
        "direct": int(direct.sum()),
        "first_contact_time": {
            "changed_to_another": int((time_moved & ~np.isnan(contact_new)).sum()),
            "changed_to_missing": int((time_moved & np.isnan(contact_new)).sum()),
            "nearer_to_the_next_action": int((time_moved & (nearer < -NOTICED)).sum()),
            "farther": int((time_moved & (nearer > NOTICED)).sum()),
        },
        "player": player,
        "team": team,
        "target_time_changed": int(moved(target, target_new).sum()),
        "target_word_changed": int((text(a["target_snapshot_source"]) != text(b["target_snapshot_source"])).sum()),
        "run_vector": {
            "with_values": [int((~np.isnan(r)).any(axis=1).sum()) for r in (run, run_new)],
            "changed": int(run_moved.sum()),
            "changed_at_the_same_target_time": int((run_moved & ~moved(target, target_new)).sum()),
        },
        "routine_changed": int((rows["dom_routine"].to_numpy() != rows_new["dom_routine"].to_numpy()).sum()),
        "shots_or_goals_changed": int(
            (rows[["n_shots", "n_goals"]] != rows_new[["n_shots", "n_goals"]]).any(axis=1).sum()
        ),
        "window_with_a_ball_with_no_position": int(in_gap.sum()),
        "corners_with_any_change": int(changed.sum()),
    }


def receiver_truth(old: dict, new: dict) -> dict:
    """The names that the receiver model gives, and why it gives none."""
    a, b = old["names"], new["names"]
    out = {}
    for what in ("rank", "proxy"):
        u, v = text(a[what]), text(b[what])
        had, has = (np.array([q is not None for q in w]) for w in (u, v))
        no_position, no_start = b["no_position"].to_numpy(dtype=bool), b["no_start"].to_numpy(dtype=bool)
        out[what] = {
            "names": [int(had.sum()), int(has.sum())],
            "lost_a_player_has_no_position": int((had & ~has & no_position).sum()),
            "lost_the_action_has_no_start_position": int((had & ~has & ~no_position & no_start).sum()),
            "lost_other": int((had & ~has & ~no_position & ~no_start).sum()),
            "came": int((~had & has).sum()),
            "another_name": int((had & has & (u != v)).sum()),
        }
    return out


# ---- one match -------------------------------------------------------------------------------------------------------


def main() -> None:
    tree, provider, match, slot, out_file = Path(sys.argv[1]), *sys.argv[2:4], Path(sys.argv[4]), Path(sys.argv[5])
    sides = {name: read(slot / "frames" / f"{name}.pkl") for name in ("released", "bridged", "proof")}
    actions = sides["released"]["actions"]
    for name in ("bridged", "proof"):
        pd.testing.assert_frame_equal(actions, sides[name]["actions"])
    out: dict = {**run_stamp(tree), "provider": provider, "match": match, "actions": len(actions)}
    out["frames"] = frame_diff(sides["released"], sides["bridged"], provider)
    out["proof_frames"] = frame_diff(sides["released"], sides["proof"], provider)
    lost = out["proof_frames"]["only_released_player_with_no_position"]
    results = slot / "results"
    out["store"] = json.loads((slot / "store.json").read_text(encoding="utf-8"))
    out["functions"], out["proof_faults"] = {}, []
    names = [n for group in sys.argv[6:] for n in json.loads((results / "old" / f"{group}.json").read_text())]
    for path in (results / "old" / f"{name}.pkl" for name in names):
        given = {side: read(results / side / path.name) for side in ("old", "new", "edits", "proof")}
        diffs = {name: function_diff(given[x], given[y]) for name, (x, y) in COMPARISONS.items()}
        for table, diff in diffs["proof"].get("tables", {}).items():
            if lost and diff.get("rows_only_first") == lost and not diff["rows_only_second"]:
                diff = {
                    **diff,
                    "rows_only_first": 0,
                }  # a table of all frames: the rows that the typed tables do not have
            if differs(diff, but=COLUMNS_OF_THE_RULES | CHECKS_OF_THE_RULES):
                out["proof_faults"].append(f"{path.stem} {table}".strip())
        if "error" in diffs["proof"]:
            out["proof_faults"].append(path.stem)
        out["functions"][path.stem] = {name: diff for name, diff in diffs.items() if diff}
        if "error" in given["old"] or "error" in given["new"]:
            continue
        old, new = given["old"]["tables"], given["new"]["tables"]
        if path.stem == "corners":
            out["corners"] = corner_truth(old, new, actions, sides["bridged"]["no_velocity"])
        if path.stem == "receiver":
            out["receiver"] = receiver_truth(old, new)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    ok = out["frames"]["ok"] and out["proof_frames"]["ok"] and out["store"]["ok"] and not out["proof_faults"]
    print(provider, match, "ok" if ok else "LOOK", file=sys.stderr)


if __name__ == "__main__":
    main()
