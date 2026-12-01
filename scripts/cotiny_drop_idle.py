from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

CAMS = ["right_cam", "wrist_cam"]


def keep_mask(s: np.ndarray, a: np.ndarray, eps: float, grip_eps: float, hold_after: int = 3) -> np.ndarray:
    T = len(s)
    motion = np.abs(a[:, :7] - s[:, :7]).max(1)
    cmd_changed = np.r_[True, a[1:, 7] != a[:-1, 7]]
    grip_moving = np.abs(s[np.minimum(np.arange(T) + 1, T - 1), 7] - s[:, 7]) > grip_eps
    after_change = np.convolve(cmd_changed.astype(int), np.ones(hold_after + 1, int))[:T] > 0
    keep = (motion >= eps) | after_change | grip_moving
    keep[0] = keep[-1] = True
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cotiny_stack3")
    ap.add_argument("--dst", default="data/cotiny_stack3_noidle")
    ap.add_argument("--eps", type=float, default=0.01, help="rad; max commanded joint motion counted as idle")
    ap.add_argument("--grip-eps", type=float, default=0.003, help="gripper opening change per step counted as moving")
    ap.add_argument("--hold-after", type=int, default=3, help="keep this many frames after each gripper command change")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "stats.json", dst / "stats.json")
    index = json.loads((src / "index.json").read_text())
    out, before, after = [], 0, 0
    for e in index:
        z = np.load(src / e["file"])
        s, a = z["state"], z["action"]
        T = min(len(s), e["frames"])
        k = keep_mask(s[:T], a[:T], args.eps, args.grip_eps, args.hold_after)
        idx = np.flatnonzero(k)
        arrs = {"state": s[idx], "action": a[idx]}
        for c in CAMS:
            off, jpg = z[f"{c}_off"], z[f"{c}_jpg"]
            parts = [jpg[off[t]:off[t + 1]] for t in idx]
            arrs[f"{c}_off"] = np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64)
            arrs[f"{c}_jpg"] = np.concatenate(parts)
        np.savez(dst / e["file"], **arrs)
        out.append({**e, "frames": int(len(idx)), "think": [e["think"][t] for t in idx]})
        before, after = before + T, after + len(idx)
    (dst / "index.json").write_text(json.dumps(out))
    print(f"{len(out)} episodes: {before} -> {after} frames ({1 - after / before:.0%} dropped) -> {dst}")


if __name__ == "__main__":
    main()
