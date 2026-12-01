from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CUBE_NAMES = {1: "first cube (onto the base)", 2: "second cube (onto the 1-cube tower)"}


def pct(a, n):
    return f"{a:3d} ({100 * a / n:3.0f}%)" if n else f"{a:3d}"


def summarise(path: Path, show_eps: bool) -> dict:
    s = json.loads(path.read_text())
    eps = s["episodes_detail"]
    n = len(eps)
    print(f"\n=== {path}  ({s.get('runner_opts') or 'default opts'}, n_action_steps={s.get('n_action_steps')}"
          + (f", expert placed the first {s['expert_stages']} cube(s)" if s.get("expert_stages") else "") + ")")
    print(f"towers {pct(sum(e['success'] for e in eps), n)}   mean stage {s['mean_stage']:.2f}   "
          f"empty closes/ep {s['empty_closes_per_ep']:.2f}")
    traced = [e for e in eps if "events" in e]
    if not traced:
        print("(no traces in this file: written before motoman_vla/eval_trace.py)")
        return {}

    by = defaultdict(list)
    for k, e in enumerate(eps, 1):
        if e.get("failure"):
            by[(e["failed_at_stage"] if "failed_at_stage" in e else e["stage"], e["failure"])].append(k)
    print("\nfailed while working on:          class                count   episodes")
    for st in sorted({k[0] for k in by}):
        what = CUBE_NAMES.get(st + 1, f"cube {st + 1}")
        tot = sum(len(v) for (a, _), v in by.items() if a == st)
        print(f"  {what:<34} (all)              {pct(tot, n)}")
        for (a, why), ks in sorted(by.items(), key=lambda x: -len(x[1])):
            if a == st:
                print(f"  {'':<34} {why:<20} {len(ks):3d}   " + (",".join(map(str, ks)) if show_eps else ""))

    rel = [x for e in traced for x in e["events"] if x["ev"] == "release" and x["cmd"] == "open"]
    if rel:
        print("\nreleases by the policy (offset from the spot on top of the tower):")
        for oc in ("placed", "missed", "off_tower", "regrasped"):
            r = [x for x in rel if x.get("outcome") == oc]
            if r:
                dxy = np.array([x["dxy"] for x in r]) * 100
                dz = np.array([x["dz"] for x in r]) * 100
                print(f"  {oc:<10} {len(r):3d}   xy offset median {np.median(dxy):4.1f} cm (max {dxy.max():4.1f})   "
                      f"height above spot median {np.median(dz):+4.1f} cm")
    slips = sum(x["ev"] == "release" and x["cmd"] == "slip" for e in traced for x in e["events"])
    knocks = Counter(("picked apart" if x["regrasp"] else "knocked")
                     for e in traced for x in e["events"] if x["ev"] == "knocked")
    print(f"  slipped out while closed: {slips}   tower losses: {dict(knocks) or 0}")

    print("\nper cube (episodes that placed it):     grasp tries   empty closes   steps to place")
    for st in range(1 + s.get("expert_stages", 0), 3):
        tries, emp, dur = [], [], []
        for e in traced:
            ev = e["events"]
            t_prev = 0 if st == 1 else next((x["t"] for x in ev if x["ev"] == "place" and x["stage"] == 1), None)
            t_pl = next((x["t"] for x in ev if x["ev"] == "place" and x["stage"] == st), None)
            if t_prev is None or t_pl is None or t_pl < t_prev:
                continue
            win = [x for x in ev if t_prev < x["t"] <= t_pl] if st == 2 else [x for x in ev if x["t"] <= t_pl]
            tries.append(sum(x["ev"] == "grasp_try" for x in win))
            emp.append(sum(x["ev"] == "empty" for x in win))
            dur.append(t_pl - t_prev)
        if tries:
            print(f"  {CUBE_NAMES[st]:<38} {np.mean(tries):5.1f}        {np.mean(emp):5.1f}        "
                  f"{np.median(dur):5.0f}  (n={len(tries)})")

    f = [e for e in traced if e.get("failure")]
    if f:
        print(f"\nfailed episodes, after their last placement: {np.mean([e['tries_after_last_place'] for e in f]):.1f} "
              f"grasp tries, {np.mean([e['empty_after_last_place'] for e in f]):.1f} empty closes on average")
    return {k: v for k, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--no-episodes", action="store_true", help="hide the episode-number lists")
    args = ap.parse_args()
    for p in args.files:
        summarise(p, not args.no_episodes)


if __name__ == "__main__":
    main()
