"""Oracle reference (refit spec 5.8): the receiver loops as they stood before that change (``iterrows`` over the
actions, the teammates and the candidates). Source: scripts/_receiver_validation.py (`trajectory_weak_labels`,
`receiver_failed_pass_accuracy`) and scripts/train_receiver_model.py (`_trajectory_winner`, `extract_candidate_rows`)
on this branch before that change -- main 6eee84ce plus this cycle's ids-by-position, so both sides read the ids from the
columns -- copied verbatim; only the names (and the two calls between them) differ. Test-only:
tests/oracles/test_receiver_extract_oracle.py and scripts/oracles/receiver_extract.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._receiver_validation import R1_CAVEAT, R4_CAVEAT, _teammates, classify_failure_mode
from scripts.train_receiver_model import (
    _LABEL_LANE_WIDTH_M,
    _PASS_TYPES,
    _SUCCESS,
    _assert_emitted_schema,
    _emitted_columns,
    _feature_names,
)
from silly_kicks.id_compat import canonical_id, same_id
from silly_kicks.tracking import link_actions_to_frames
from silly_kicks.tracking._receiver import NoReleaseDirectionError, geometric_proxy_receiver, receiver_candidate_features


def trajectory_weak_labels_reference(
    actions: pd.DataFrame, frames: pd.DataFrame, *, links: pd.DataFrame | None = None, min_travel_m: float = 5.0
) -> pd.DataFrame:
    """One row per intercepted failed pass: the weak-labelled intended receiver + a ``covered`` flag.

    ``covered`` iff the ball travelled >= ``min_travel_m`` toward an unambiguous teammate on the
    forward-projected release->intercept ray (R4). Uncovered rows are the R1 hard tail.
    """
    from scripts._rq_corpus import _acting_attacks_rtl, to_frame_coords

    if links is None:
        links, _ = link_actions_to_frames(actions, frames)
    fmode = dict(zip(actions["action_id"].to_numpy(), classify_failure_mode(actions).to_numpy(), strict=True))
    frame_of = dict(zip(links["action_id"].to_numpy(), links["frame_id"].to_numpy(), strict=True))
    by_frame = {canonical_id(fid): g for fid, g in frames.groupby("frame_id")}
    rows = []
    action_ids = actions["action_id"].to_numpy()  # by position; an iterrows row upcasts to float
    for p, (_, act) in enumerate(actions.iterrows()):
        aid = action_ids[p]
        if fmode.get(aid) != "intercepted":
            continue
        start = np.array([float(act["start_x"]), float(act["start_y"])], dtype=np.float64)
        end = np.array([float(act["end_x"]), float(act["end_y"])], dtype=np.float64)
        travel = float(np.linalg.norm(end - start))  # magnitude is reflection-invariant -> gate in either frame
        weak_id, covered = pd.NA, False
        fr = by_frame.get(canonical_id(frame_of.get(aid)))
        if travel >= min_travel_m and fr is not None:
            # Reproject the action-LTR release+end into the FRAME convention (ADR-028) so the ray and the
            # frame teammates share one coordinate system; otherwise an away action mixes an action-LTR
            # release with frame teammates and weak-labels the wrong lane (C-H1).
            attacks_rtl = _acting_attacks_rtl(fr, act["team_id"])
            release = np.array(to_frame_coords(start[0], start[1], attacks_rtl), dtype=np.float64)
            end_f = np.array(to_frame_coords(end[0], end[1], attacks_rtl), dtype=np.float64)
            u = (end_f - release) / travel
            best_perp, best_id = np.inf, pd.NA
            for _, tm in _teammates(fr, act["team_id"], act["player_id"]).iterrows():
                rel = np.array([float(tm["x"]) - release[0], float(tm["y"]) - release[1]], dtype=np.float64)
                proj = float(rel @ u)
                if proj <= 0.0:  # forward of the passer only (projected meeting point, R4)
                    continue
                perp = float(np.linalg.norm(rel - proj * u))
                if perp < best_perp:
                    best_perp, best_id = perp, canonical_id(tm["player_id"])
            if best_id is not pd.NA and best_perp <= min_travel_m:  # unambiguous: within a lane width
                weak_id, covered = best_id, True
        rows.append({"action_id": aid, "weak_receiver_id": weak_id, "covered": covered})
    return pd.DataFrame(rows, columns=["action_id", "weak_receiver_id", "covered"])


def receiver_failed_pass_accuracy_reference(model, actions: pd.DataFrame, frames: pd.DataFrame, *, links=None) -> dict:
    """Model vs geometric-proxy top-1 on the trajectory-validated failed subset (H1) -- an UPPER BOUND (R1)."""
    if links is None:
        links, _ = link_actions_to_frames(actions, frames)
    labels = trajectory_weak_labels_reference(actions, frames, links=links)
    covered = labels[labels["covered"]]
    frame_of = dict(zip(links["action_id"].to_numpy(), links["frame_id"].to_numpy(), strict=True))
    by_frame = {canonical_id(fid): g for fid, g in frames.groupby("frame_id")}
    act_of = {a["action_id"]: a for _, a in actions.iterrows()}
    n = model_hits = proxy_hits = 0
    for _, lab in covered.iterrows():
        fr = by_frame.get(canonical_id(frame_of.get(lab["action_id"])))
        act = act_of.get(lab["action_id"])
        if fr is None or act is None:
            continue
        ranked = model.rank(act, fr)
        if ranked.empty:
            continue
        n += 1
        truth = str(lab["weak_receiver_id"])
        if str(ranked.index[0]) == truth:
            model_hits += 1
        try:
            proxy = geometric_proxy_receiver(act, fr)
        except NoReleaseDirectionError:
            proxy = None  # ball-less frame -> the velocity-based proxy can't compute (Q5); model still scored
        if proxy is not None and str(proxy) == truth:
            proxy_hits += 1
    n_intercepted = int((classify_failure_mode(actions) == "intercepted").sum())
    return {
        "top1": model_hits / n if n else float("nan"),
        "top1_proxy": proxy_hits / n if n else float("nan"),
        "n_scored": n,
        "n_covered": int(covered.shape[0]),
        "n_intercepted": n_intercepted,
        "coverage": (covered.shape[0] / n_intercepted) if n_intercepted else float("nan"),
        "r1_caveat": R1_CAVEAT,
        "r4_caveat": R4_CAVEAT,
    }


def trajectory_winner_reference(teammates: pd.DataFrame, release: np.ndarray, reception: np.ndarray, lane_width: float):
    """``candidate_id`` of the teammate nearest the release->reception ray (forward of the passer), within
    ``lane_width`` (Q1 reception anchor + Q2 tight bound). ``None`` when none is clearly on the ray -- the
    pass is then dropped, never guessed onto the nearest visible teammate."""
    ray = reception - release
    length = float(np.linalg.norm(ray))
    if length < 1e-9:
        return None
    u = ray / length
    best_perp, best_id = np.inf, None
    for _, tm in teammates.iterrows():
        rel = np.array([float(tm["x"]), float(tm["y"])], dtype=np.float64) - release
        proj = float(rel @ u)
        if proj <= 0.0:  # forward of the passer only
            continue
        perp = float(np.linalg.norm(rel - proj * u))
        if perp < best_perp:
            best_perp, best_id = perp, canonical_id(tm["player_id"])
    return best_id if best_perp <= lane_width else None


def extract_candidate_rows_reference(
    actions: pd.DataFrame, frames: pd.DataFrame, *, feature_set: str = "public", labeling_strategy: str = "id"
) -> pd.DataFrame:
    """Per completed pass, one row per teammate candidate: features + a single-receiver label.

    ``labeling_strategy`` (Q4, from :func:`labeling_strategy_for_provider`): ``"id"`` labels the candidate
    whose real id is the observed next-touch receiver (identity providers; a no-match pass is DROPPED);
    ``"trajectory"`` labels the candidate nearest the release->reception ray within ``_LABEL_LANE_WIDTH_M``
    (identity-less SB360; an ambiguous pass is DROPPED). Both anchor the reception on the SAME next-touch
    action the label identity comes from (Q1). A ball-less owner frame is skipped (Q5), never a crash.
    """
    from silly_kicks.spadl.utils import _resolve_next_touch_positions, resolve_next_touch_receiver
    from silly_kicks.tracking._receiver import (
        NoReleaseDirectionError,
        _acting_attacks_rtl,
        _passer_xy,
        _split_players,
    )

    links, _ = link_actions_to_frames(actions, frames)
    a = actions.reset_index(drop=True)  # positional alignment for _resolve_next_touch_positions/receiver
    positions = _resolve_next_touch_positions(a)  # Int64 positional index of the next same-team touch
    receiver = resolve_next_touch_receiver(a, positions=positions)  # id, from that SAME action (Q1)
    frame_of = dict(zip(links["action_id"].to_numpy(), links["frame_id"].to_numpy(), strict=True))
    by_frame = {canonical_id(fid): g for fid, g in frames.groupby("frame_id")}
    # the ids come from the columns by position; an iterrows row upcasts an all-numeric table to float
    game_ids, action_ids = a["game_id"].to_numpy(), a["action_id"].to_numpy()
    rows = []
    for p, (_idx, act) in enumerate(a.iterrows()):  # p is the positional index (a is reset_index)
        if act["type_id"] not in _PASS_TYPES or int(act["result_id"]) != _SUCCESS:
            continue  # train on COMPLETED passes only
        fr = by_frame.get(canonical_id(frame_of.get(action_ids[p])))
        if fr is None:
            continue
        try:
            feats = receiver_candidate_features(act, fr, feature_set=feature_set)
        except NoReleaseDirectionError:
            continue  # Q5: ball-less owner frame -> skip this pass (never crash the match)
        if feats.empty:
            continue
        if labeling_strategy == "id":
            obs = receiver.iloc[p]
            if obs is None or (isinstance(obs, float) and np.isnan(obs)) or obs is pd.NA:
                continue  # no resolvable receiver -> drop
            matches = [cid for cid in feats["candidate_id"] if same_id(cid, obs)]
            if len(matches) != 1:  # Q4: identity provider, receiver off-frame / not unique -> DROP
                continue
            winner = matches[0]
        else:  # trajectory
            npos = positions.iloc[p]
            if pd.isna(npos):
                continue  # no next touch -> no reception anchor -> drop
            nxt = a.iloc[int(npos)]
            attacks_rtl = _acting_attacks_rtl(fr, act["team_id"])  # reproject action coords -> frame coords

            def _to_frame(x, y, _rtl=attacks_rtl):
                return (105.0 - float(x), 68.0 - float(y)) if _rtl else (float(x), float(y))

            release = np.array(_to_frame(act["start_x"], act["start_y"]), dtype=np.float64)
            reception = np.array(_to_frame(nxt["start_x"], nxt["start_y"]), dtype=np.float64)
            # same passer-exclusion as the feature candidates, so the winner is always among them (Q4/A-F1)
            teammates, _opp = _split_players(fr, act["team_id"], act["player_id"], passer_xy=_passer_xy(act, fr))
            winner = trajectory_winner_reference(teammates, release, reception, _LABEL_LANE_WIDTH_M)
            if winner is None:  # Q2: ambiguous -> DROP (never all-zero, never label-nearest-regardless)
                continue
        for _, cf in feats.iterrows():
            rows.append(
                {
                    **{c: cf[c] for c in _feature_names(feature_set)},
                    "candidate_id": cf["candidate_id"],
                    "label": 1 if same_id(cf["candidate_id"], winner) else 0,
                    "game_id": game_ids[p],
                    "action_id": action_ids[p],
                    "n_candidates": len(feats),
                }
            )
    cols = _emitted_columns(feature_set)
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    _assert_emitted_schema(df, cols)  # keys rows ACTUALLY carry vs the declaration (4.77.1)
    return df[cols]  # deterministic column order, AFTER the schema assertion
