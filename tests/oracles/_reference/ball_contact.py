"""Oracle reference (refit spec 5.8b and 9): ``detect_ball_contacts`` and ``_attribute`` as they stand after the
overhead rule, before the per-candidate player lookup moved to arrays. Source: silly_kicks/tracking/_ball_contact.py
on this branch after the overhead rule, copied verbatim with their names, so ``detect_ball_contacts`` calls this
module's ``_attribute``. The helpers the array lookup does not change are imported from the live module. Test-only:
tests/oracles/test_ball_contact_oracle.py and scripts/oracles/ball_contact.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks.tracking._ball_contact import (
    _CONTACT_COLUMNS,
    _DEFAULT_PARAMS,
    CONTACT_SOURCE_VALUES,
    BallContactParams,
    _confidence,
    _empty_contacts,
    _merge_clusters,
    _rdp,
    _segments,
    _time_window,
    _velocity_breaks,
    _velocity_change_at,
)
from silly_kicks.tracking.schema import Z_SOURCE_VALUES


def _attribute(cand_pos, bx, by, bz, zsrc, players, params: BallContactParams):
    """Attribute a candidate frame to the nearest playable player.

    ``bx``/``by``/``bz`` are the ball coordinate arrays for the segment, ``zsrc`` the per-row ``z_source`` (ADR-125),
    and ``cand_pos`` indexes the candidate frame. ``players`` is a DataFrame with ``player_id``/``x``/``y`` columns for
    that frame. Returns ``(player_id, distance)`` for the nearest player within the attribution radius, else
    ``(pd.NA, nan)``.

    The overhead rule (refit 4.144.0): a ball above ``contact_max_z_m`` is overhead -- not a contact (NA) -- only when
    its z is a MEASUREMENT (``z_source == "measured"``). An estimated or absent z never removes a contact, and a NaN z
    never does: a height the provider did not measure cannot rule a touch out. The contact table's ``aerial_source``
    is that same ``z_source`` (the mark of the rule). No data-profile switch.
    """
    z = bz[cand_pos]
    overhead = bool(not np.isnan(z) and z > params.contact_max_z_m and str(zsrc[cand_pos]) == "measured")
    playable = not overhead
    if not playable or players is None or len(players) == 0:
        return pd.NA, float("nan")
    px = players["x"].to_numpy(dtype=np.float64, copy=True)
    py = players["y"].to_numpy(dtype=np.float64, copy=True)
    d = np.hypot(px - float(bx[cand_pos]), py - float(by[cand_pos]))
    finite = np.isfinite(d)
    if not finite.any():
        return pd.NA, float("nan")
    near = finite & (d <= params.contact_radius_m)
    pool = near if near.any() else (finite & (d <= params.contact_exist_radius_m))
    if not pool.any():
        return pd.NA, float("nan")
    cand_idx = np.where(pool)[0]
    best = cand_idx[int(np.argmin(d[cand_idx]))]
    return players["player_id"].iloc[int(best)], float(d[best])


def detect_ball_contacts(frames: pd.DataFrame, *, params: BallContactParams = _DEFAULT_PARAMS) -> pd.DataFrame:
    """Detect candidate ball contacts from tracking frames (TF-79 primitive).

    Pure: does not mutate ``frames``. Returns one row per candidate contact with
    columns ``period_id, frame_id, time_seconds, player_id, contact_x, contact_y,
    confidence, is_aerial, contact_source``. "Unresolved" candidates (a motion
    break with no playable player in range, or an undetected ball) are KEPT as
    rows with ``player_id=<NA>``, ``confidence=NaN``, ``contact_source="unresolved"``
    (E7 -- never a guess). ``is_aerial`` is ``<NA>`` where ``z`` is NaN.
    """
    from silly_kicks._frame_index import group_rows
    from silly_kicks.id_compat import restore_id_dtype
    from silly_kicks.tracking.preprocess._dedup import trajectory_dedup_mask

    required = {"is_ball", "period_id", "frame_id", "time_seconds", "x", "y"}
    missing = required - set(frames.columns)
    if missing:
        raise ValueError(f"detect_ball_contacts requires frame columns {sorted(missing)}")

    ball = frames.loc[frames["is_ball"].to_numpy(dtype=bool)]
    players = frames.loc[~frames["is_ball"].to_numpy(dtype=bool)]
    if len(ball) == 0:
        return _empty_contacts(frames)

    ball_by_period = group_rows(ball, "period_id")
    players_by_frame = group_rows(players, ("period_id", "frame_id"))

    rows: list[dict] = []
    for pid in ball_by_period.keys():
        seg_df = ball_by_period.get(pid).sort_values("frame_id")
        fid = seg_df["frame_id"].to_numpy(dtype=np.int64, copy=True)
        tt = seg_df["time_seconds"].to_numpy(dtype=np.float64, copy=True)
        bx = seg_df["x"].to_numpy(dtype=np.float64, copy=True)
        by = seg_df["y"].to_numpy(dtype=np.float64, copy=True)
        bz = seg_df["z"].to_numpy(dtype=np.float64, copy=True) if "z" in seg_df else np.full(len(seg_df), np.nan)
        # z_source (ADR-125): provenance of the ball z -- "measured" | "estimated" | "absent". FAIL-SAFE
        # default "absent" when the column is missing (a legacy/synthetic caller) -> honest-NaN is_aerial,
        # never a false boolean.
        zsrc = (
            seg_df["z_source"].astype(object).to_numpy()
            if "z_source" in seg_df
            else np.full(len(seg_df), "absent", dtype=object)
        )
        fr = seg_df["frame_rate"].to_numpy(dtype=np.float64, copy=True) if "frame_rate" in seg_df else np.array([])
        # Collapse consecutive-duplicate ball positions before any consecutive-frame differencing:
        # a duplicate frame gives velocity 0, so a run of duplicates makes a 0<->real velocity
        # sawtooth that masks real breaks (the GS under-detection; provider-agnostic, harmless where
        # there are no duplicates). Original frame_ids are preserved -> player attribution unchanged.
        keep = trajectory_dedup_mask(bx, by)
        fid, tt, bx, by, bz, zsrc = fid[keep], tt[keep], bx[keep], by[keep], bz[keep], zsrc[keep]
        finite_fr = fr[np.isfinite(fr)] if len(fr) else np.array([])
        if len(finite_fr) and finite_fr[0] > 0:
            frame_period = 1.0 / float(finite_fr[0])
        else:
            dt = np.diff(tt)
            dt = dt[np.isfinite(dt) & (dt > 0)]
            frame_period = float(np.median(dt)) if len(dt) else 0.0

        finite = np.isfinite(bx) & np.isfinite(by)
        for lo, hi in _segments(finite):
            if hi - lo < 2:
                continue
            sxy = np.column_stack([bx[lo:hi], by[lo:hi]])
            st = tt[lo:hi]
            rdp_keep = _rdp(sxy, params.rdp_epsilon_m)
            rdp_keep[0] = rdp_keep[-1] = False  # endpoints are not contacts
            vmask, vmag = _velocity_breaks(sxy, st, params)

            cand_local = sorted(set(np.where(rdp_keep)[0].tolist()) | set(np.where(vmask)[0].tolist()))
            if not cand_local:
                continue
            mag = {}
            source = {}
            tmap = {}
            for p in cand_local:
                is_rdp = bool(rdp_keep[p])
                is_vel = bool(vmask[p])
                source[p] = "both" if (is_rdp and is_vel) else ("rdp" if is_rdp else "velocity_break")
                mag[p] = float(vmag[p]) if is_vel else 0.0
                tmap[p] = float(st[p])
            merged = _merge_clusters(cand_local, mag, source, tmap, params, frame_period=frame_period)

            for cand in merged:
                gp = lo + cand.frame_pos
                dv = _velocity_change_at(bx, by, tt, gp, 0.12)
                # OPT-IN hard floor (default 0.0 -> never drops; preserves every candidate).
                if np.isfinite(dv) and dv < params.min_velocity_change_ms:
                    continue
                players_here = players_by_frame.get(pid, int(fid[gp]))
                attr_id, dist = _attribute(gp, bx, by, bz, zsrc, players_here, params)
                z_here = bz[gp]
                # ADR-125: is_aerial is honest-NaN unless z is a trustworthy MEASUREMENT (z_source
                # "measured"); "estimated" (SkillCorner) and "absent" (SB360) -> <NA>.
                z_src_here = str(zsrc[gp])
                if z_src_here != "measured" or np.isnan(z_here):
                    is_aerial = pd.NA
                else:
                    is_aerial = bool(z_here > params.aerial_z_m)
                a, b = _time_window(tt, gp, 0.2)
                detection_quality = float(finite[a:b].mean())
                if pd.isna(attr_id):
                    conf = float("nan")
                    src = "unresolved"
                else:
                    proximity = 1.0 - (dist / params.contact_exist_radius_m)
                    source_weight = 1.0 if cand.source == "both" else 0.5
                    dv_for_conf = dv if np.isfinite(dv) else 0.0
                    conf = _confidence(
                        dv_for_conf, source_weight, proximity, detection_quality, dv_scale_ms=params.dv_scale_ms
                    )
                    src = cand.source
                rows.append(
                    {
                        "period_id": int(pid),
                        "frame_id": int(fid[gp]),
                        "time_seconds": float(tt[gp]),
                        "player_id": attr_id,
                        "contact_x": float(bx[gp]),
                        "contact_y": float(by[gp]),
                        "velocity_change_ms": float(dv) if np.isfinite(dv) else float("nan"),
                        "confidence": conf,
                        "is_aerial": is_aerial,
                        "aerial_source": z_src_here,
                        "contact_source": src,
                    }
                )

    if not rows:
        return _empty_contacts(frames)

    out = pd.DataFrame(rows, columns=list(_CONTACT_COLUMNS))
    out = out.sort_values(["period_id", "frame_id"], kind="stable").reset_index(drop=True)
    out["player_id"] = restore_id_dtype(out["player_id"].to_numpy(dtype=object), frames["player_id"].dtype)
    out["is_aerial"] = out["is_aerial"].astype("boolean")
    out["aerial_source"] = pd.Categorical(out["aerial_source"], categories=Z_SOURCE_VALUES)
    out["contact_source"] = pd.Categorical(out["contact_source"], categories=CONTACT_SOURCE_VALUES)
    return out
