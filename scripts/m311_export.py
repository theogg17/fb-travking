"""Export the selected visual trajectory, keeping identity and inferred gaps separate."""

import csv
import sys
from itertools import pairwise

import numpy as np

from scripts.m38_agents import bridge, norm
from scripts.m39_export import clear
from scripts.m39_review import conflicts, point
from scripts.m311_patches import source
from scripts.m311_paths import ROOT, candidates


def verify(base, p, pool, z):
    np.testing.assert_equal(z["base"], base)
    y, idx, support = z["selected"], z["idx"], z["support"]
    protected = z["protected"]
    np.testing.assert_equal(y[protected], base[protected])
    if set(conflicts(y)) - set(conflicts(base)):
        raise ValueError("New jump")
    for t in np.flatnonzero((idx != -1) | (support >= 0)):
        if support[t] >= 0:
            q = pool[t, support[t]]
            if q[2] < 42 or idx[t] >= 0:
                raise ValueError("Invalid support")
        elif idx[t] >= 0:
            path = p[idx[t]]
            if path[1] != t:
                raise ValueError("Wrong frame")
            q = path[2:]
            if not (pool[t] == q).all(1).any():
                raise ValueError("Not in pool")
        elif idx[t] == -2 and np.isnan(y[t]).all():
            continue
        else:
            raise ValueError("Bad source")
        np.testing.assert_equal(q[:2], y[t])
    unchanged = (idx == -1) & (support < 0)
    np.testing.assert_equal(y[unchanged], base[unchanged])


def run(m):
    rows, base, p, _ = source(m)
    with np.load(ROOT / f"arms-{m}.npz") as z:
        verify(base, p, candidates(m), z)
        background = z["background"]
        y, ids, air, extra, protected = [
            z[k] for k in ("selected", "idx", "air", "support", "protected")
        ]
    changed = (ids != -1) | (extra >= 0)
    edge = {t for pair in conflicts(y) for t in pair}
    # Preserve history of previous decisions and invalidate dependent context.
    for i, r in enumerate(rows):
        r.update(
            m39_x_px=r["x_px"],
            m39_y_px=r["y_px"],
            m39_source=r["source"],
            m39_state=r["state"],
            m39_estimated_x_px=r["estimated_x_px"],
            m39_estimated_y_px=r["estimated_y_px"],
            m39_decision=r["decision"],
            m39_reason=r["reason"],
            decision="keep",
            reason="",
            path_id="",
            check_jump=int(i in edge),
        )
        if changed[i]:
            clear(r)
            if np.isfinite(y[i, 0]):
                linked = extra[i] >= 0
                k = ids[i - 1] if linked else ids[i]
                r.update(
                    decision="replace" if np.isfinite(base[i, 0]) else "add",
                    reason="two_sided" if linked else "motion_path",
                    source="peak_bridge"
                    if linked
                    else ("upper_path" if p[k, 5] else "small_path"),
                    x_px=int(y[i, 0]),
                    y_px=int(y[i, 1]),
                    state="possible_flight" if air[i] else "free_or_unknown",
                    path_id=int(p[k, 0]),
                    projection="blocked",
                )
            else:
                r.update(
                    decision="withdraw",
                    reason="persistent_background"
                    if background[i]
                    else "rival_boundary",
                )
        elif not protected[i] and changed[max(0, i - 3) : i + 4].any():
            r.update(
                turn="", actor_slot="", actor_x_px="", actor_y_px="", collective_vote=""
            )
            if r["state"] in ("possible_contact", "possible_carry"):
                r["state"] = "free_or_unknown"
    for a, b in pairwise(np.flatnonzero(np.isfinite(base[:, 0]))):
        if b - a < 2 or not changed[max(0, a - 1) : b + 2].any():
            continue
        for i in range(a + 1, b):
            if not protected[i] and rows[i]["estimated_x_px"]:
                clear(rows[i])
                rows[i].update(decision="invalidate", reason="anchor_changed")
    people = np.load(f"runs/m37/people-{m}.npy")
    for a, b in pairwise(np.flatnonzero(np.isfinite(y[:, 0]))):
        if not (2 <= b - a <= 4 and a >= 1 and b + 1 < len(y)):
            continue
        span = slice(a - 1, b + 2)
        if not changed[span].any() or protected[span].any() or air[span].any():
            continue
        if any(
            rows[i]["decision"] == "withdraw" or rows[i]["m39_decision"] == "withdraw"
            for i in range(a + 1, b)
        ):
            continue
        if not np.isfinite(y[[a - 1, b + 1]]).all():
            continue
        result = bridge(np.arange(a - 1, b + 2), y[[a - 1, a, b, b + 1]], people[span])
        if result is None:
            continue
        points, state = result
        for i, xy in enumerate(points, a + 1):
            rows[i].update(
                estimated_x_px=round(xy[0], 2),
                estimated_y_px=round(xy[1], 2),
                decision="estimate",
                reason="bounded_gap",
                state=state,
                projection="blocked",
            )
    for i, r in enumerate(rows):
        np.testing.assert_equal(point(r), y[i])
        if r["estimated_x_px"] and (r["x_px"] or r["projection"] != "blocked"):
            raise ValueError("Mixed evidence")
        if (
            r["m39_decision"] == "withdraw"
            and norm(point(r, "previous_") - point(r)) <= 10
        ):
            raise ValueError("Rejected position reused")
    with (ROOT / f"M311_{m}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
