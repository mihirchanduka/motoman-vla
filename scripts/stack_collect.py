from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import shutil
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from motoman_vla import config as C
from motoman_vla.labels import colors_of, plan_text, think_labels

_ENV = None


def _worker_init():
    global _ENV
    from motoman_vla.env import MotomanShelfEnv

    _ENV = MotomanShelfEnv()


def _jpeg(img: np.ndarray, size: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).resize((size, size), Image.BILINEAR).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _collect_episode(job):
    from motoman_vla.stack_data import run_stack_episode

    seed, kind, mode, order, size = job
    r = run_stack_episode(_ENV, seed, kind, mode, order=order, render=True)
    if not r["success"]:
        return job, None, r["reason"]
    fr = r["frames"]
    state = np.stack([f["state"] for f in fr]).astype(np.float32)
    action = np.stack([f["action"] for f in fr]).astype(np.float32)
    jpgs = {}
    for cam in C.POLICY_CAMERAS:
        encoded = [_jpeg(f["images"][cam], size) for f in fr]
        jpgs[f"{cam}_off"] = np.cumsum([0] + [len(b) for b in encoded]).astype(np.int64)
        jpgs[f"{cam}_jpg"] = np.frombuffer(b"".join(encoded), np.uint8)
    packed = {
        "instruction": r["instruction"],
        "state": state,
        "action": action,
        "jpgs": jpgs,
        "meta": {k: r[k] for k in ("mode", "order", "record_from", "replans", "steps") if k in r}
        | {k: r[k] for k in ("miss", "wrong_cube") if k in r},
    }
    return job, packed, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="stack3", choices=["stack2", "stack3"])
    ap.add_argument("--out", default="", help="output CoTiny dataset dir (default: data/cotiny_<kind>)")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=192, help="JPEG frame resolution (square)")
    ap.add_argument("--mix", default="clean=0.3,burst=0.3,miss=0.15,wrong=0.15,takeover=0.1")
    ap.add_argument(
        "--orders-per-layout",
        type=int,
        default=2,
        help="K different stacking orders per layout (identical first frame, different instruction)",
    )
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out or f"data/cotiny_{args.kind}")
    mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
    modes, probs = list(mix), np.array(list(mix.values())) / sum(mix.values())

    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists (pass --overwrite)")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    n_stack = int(args.kind[-1])
    rng = np.random.default_rng(args.seed)

    def jobs():
        i = 0
        while True:
            seed = 10_000_000 + args.seed * 1_000_000 + i
            for _ in range(args.orders_per_layout):
                order = [int(c) for c in rng.permutation(C.N_CUBES)[:n_stack]]
                yield (seed, args.kind, str(rng.choice(modes, p=probs)), order, args.size)
            i += 1

    def results(pool):
        gen = jobs()
        inflight = deque(pool.apply_async(_collect_episode, (next(gen),)) for _ in range(2 * args.workers))
        while True:
            res = inflight.popleft().get()
            inflight.append(pool.apply_async(_collect_episode, (next(gen),)))
            yield res

    kept, tried, rejected = Counter(), 0, Counter()
    index, all_s, all_a = [], [], []
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init) as pool:
        for job, ep, reason in results(pool):
            tried += 1
            if ep is None:
                rejected[f"{job[2]}:{reason.split('/')[0]}"] += 1
                continue
            ep_idx = len(index)
            fname = f"ep_{ep_idx:06d}.npz"
            state, action = ep["state"], ep["action"]
            instr = ep["instruction"]
            colors = colors_of(instr)
            meta = ep["meta"]
            wrong = None
            if meta.get("mode") == "wrong" and meta.get("wrong_cube") is not None:
                order = meta.get("order", [])
                wrong = colors[order.index(meta["wrong_cube"])] if meta["wrong_cube"] in order else "wrong"
            think = think_labels(action[:, 7], colors, stage0=0, holding_wrong=wrong)
            np.savez(out / fname, state=state, action=action, **ep["jpgs"])
            index.append({
                "episode": ep_idx,
                "file": fname,
                "frames": int(len(action)),
                "instruction": instr,
                "colors": colors,
                "plan": plan_text(colors),
                "think": think,
                "mode": meta.get("mode", "clean"),
                "seed": job[0],
                "order": meta.get("order", []),
            })
            all_s.append(state)
            all_a.append(action)
            kept[job[2]] += 1
            total = len(index)
            print(
                f"[{total}/{args.episodes}] {job[2]:8s} seed={job[0]} {instr!r} len={len(action)} | "
                f"tried={tried} kept={dict(kept)} rejected={dict(rejected)} | {(time.time() - t0) / total:.1f}s/ep",
                flush=True,
            )
            if total >= args.episodes:
                break
        pool.terminate()

    S, A = np.concatenate(all_s), np.concatenate(all_a)
    stats = {
        "state_mean": S.mean(0).tolist(),
        "state_std": (S.std(0) + 1e-6).tolist(),
        "action_mean": A.mean(0).tolist(),
        "action_std": (A.std(0) + 1e-6).tolist(),
    }
    (out / "stats.json").write_text(json.dumps(stats))
    (out / "index.json").write_text(json.dumps(index))
    print(f"done: {len(index)} episodes, {sum(e['frames'] for e in index)} frames -> {out}")


if __name__ == "__main__":
    main()
