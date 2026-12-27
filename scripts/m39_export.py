"""Audit trail for revisions. Never bridge a deliberately withdrawn position."""

import csv
import sys
from itertools import pairwise

import numpy as np

from scripts.m38_agents import infer, norm, turns
from scripts.m38_track import OLD
from scripts.m39_review import ROOT, chunks, conflicts, load


def clear(r):
    r.update(
        x_px="",
        y_px="",
        source="",
        projection="blocked",
        estimated_x_px="",
        estimated_y_px="",
        actor_slot="",
        actor_x_px="",
        actor_y_px="",
        collective_vote="",
        state="unresolved",
        turn="",
    )


def export(m):
    rows, b, air = load(m)
    z = np.load(ROOT / f"review-{m}.npz")
    np.testing.assert_equal(b, z["base"])
    y, tags = z["selected"], z["tags"]
    p = np.load(OLD / f"people-{m}.npy")
    changed = tags != ""
    edge = {j for pair in conflicts(y) for j in pair}
    events = turns(y, p, air)
    for i, r in enumerate(rows):
        decision = "keep"
        if changed[i]:
            decision = "replace" if np.isfinite(y[i, 0]) else "withdraw"
        reason = tags[i] or (
            "jump" if i in edge else "check_body" if z["watch"][i] else ""
        )
        r.update(
            previous_x_px=r["x_px"],
            previous_y_px=r["y_px"],
            previous_source=r["source"],
            decision=decision,
            reason=reason,
            check_jump=int(i in edge),
        )
        if changed[i]:
            clear(r)
            if decision == "replace":
                r.update(
                    x_px=int(y[i, 0]),
                    y_px=int(y[i, 1]),
                    source="revised",
                    state="free_or_unknown",
                    projection="unverified",
                )
        if not air[i] and changed[max(0, i - 2) : i + 3].any():
            r["turn"] = events[i]
            if r["state"] == "possible_contact":
                r["state"] = "free_or_unknown"
    # Invalidate estimates whose boundary observations have changed.
    for a, c in pairwise(np.flatnonzero(np.isfinite(b[:, 0]))):
        if c == a + 1 or not changed[max(0, a - 1) : c + 2].any():
            continue
        for j in range(a + 1, c):
            if not air[j] and rows[j]["estimated_x_px"]:
                clear(rows[j])
                rows[j].update(decision="invalidate", reason="anchor_changed")
    visible = np.flatnonzero(np.isfinite(y[:, 0]) & ~air)
    for t in np.split(
        visible,
        np.flatnonzero(
            (np.diff(visible) > 1) | (norm(np.diff(y[visible], axis=0)) > 55)
        )
        + 1,
    ):
        if not len(t) or not changed[max(0, t[0] - 1) : t[-1] + 2].any():
            continue
        for i in t:
            r = rows[i]
            r.update(actor_slot="", actor_x_px="", actor_y_px="", collective_vote="")
            if r["state"] == "possible_carry":
                r["state"] = "free_or_unknown"
        if len(t) < 4:
            continue
        _, slots, vote = infer(t, y[t], p[t])
        for i, j, w in zip(t, slots, vote):
            r = rows[i]
            r["collective_vote"] = round(float(w), 4)
            if j < 0:
                continue
            r.update(
                actor_slot=int(j),
                actor_x_px=round(p[i, j, 0], 2),
                actor_y_px=round(p[i, j, 1], 2),
            )
            if r["state"] == "free_or_unknown":
                r["state"] = "possible_carry"
    with (ROOT / f"M39_{m}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def intervals(m):
    z = np.load(ROOT / f"review-{m}.npz")
    for t in chunks(z["base"]):
        key = np.where(z["watch"][t] & (z["tags"][t] == ""), "check_body", z["tags"][t])
        for j in np.split(np.arange(len(t)), np.flatnonzero(key[1:] != key[:-1]) + 1):
            if key[j[0]]:
                yield [m, t[j[0]], t[j[-1]], len(j), key[j[0]]]


if __name__ == "__main__":
    for m in sys.argv[1:]:
        export(m)
