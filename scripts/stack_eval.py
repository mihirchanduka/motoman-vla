from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from motoman_vla import config as C
from motoman_vla.env import MotomanShelfEnv
from motoman_vla.eval_trace import EvalTracer
from motoman_vla.state_expert import StackStateExpert

SPLIT_SEEDS = {"val": 50_000_000, "test": 60_000_000}

_W_ENV = None
_W_RUNNER = None


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def run_policy(env, runner, seed, kind, order, max_steps, frames=None, expert_stages=0):
    obs, info = env.reset(seed=seed, task_kind=kind, target=order)
    if expert_stages:
        from motoman_vla.dagger import expert_prefix
        obs, _ = expert_prefix(env, obs, expert_stages, np.random.default_rng([seed, *order]))
        if obs is None:
            return None
    runner.reset()
    tracer = EvalTracer(env)
    first_lift, stage, empty, was_empty = None, 0, 0, False
    ok = False
    for k in range(max_steps):
        a = runner.act(obs, info["instruction"])
        obs, si = env.step(a)
        tracer.step(k)
        if frames is not None:
            frames.append(np.concatenate([obs["images"][c] for c in C.POLICY_CAMERAS], axis=1))
        stage = max(stage, env.stack_stage())
        if first_lift is None:
            for i in range(C.N_CUBES):
                if env.cube_grasped(i) and env.cube_pos(i)[2] > C.SHELF_FLOOR_Z + C.CUBE_HALF + 0.03:
                    first_lift = i
        e = env.gripper_pos() > 0.9
        empty += e and not was_empty
        was_empty = e
        if si["success"]:
            ok = True
            break
    return {
        "seed": seed, "order": order, "instruction": info["instruction"], "success": ok, "stage": stage,
        "first_lift": first_lift, "grounded": first_lift == order[expert_stages + 1],
        "empty_closes": int(empty), "steps": k + 1, **tracer.finish(ok),
    }


def _worker_init(ckpt: str, n_action_steps: int, opts: dict):
    global _W_ENV, _W_RUNNER
    from motoman_vla.cotiny import CoTinyRunner

    _W_ENV = MotomanShelfEnv()
    _W_RUNNER = CoTinyRunner(ckpt, n_action_steps=min(n_action_steps, 8), **opts)


def _worker_run(job):
    idx, seed, kind, order, max_steps, expert_stages, want_video = job
    _W_RUNNER.reset_stats()
    frames = [] if want_video else None
    r = run_policy(_W_ENV, _W_RUNNER, seed, kind, order, max_steps, frames, expert_stages)
    return idx, seed, order, r, list(_W_RUNNER.latencies_ms), frames


def _collect_jobs(env, start_seed: int, layouts: int, orders_per: int, kind: str) -> list[tuple[int, list[int]]]:
    n_stack = int(kind[-1])
    rng = np.random.default_rng(start_seed)
    jobs, seed, kept = [], start_seed, 0
    while kept < layouts:
        env.reset(seed=seed, task_kind=kind)
        pl = StackStateExpert(env, rng=np.random.default_rng(0)).make_plan()
        if pl is None or not pl.complete:
            seed += 1
            continue
        orders = []
        while len(orders) < orders_per:
            o = [int(c) for c in rng.permutation(C.N_CUBES)[:n_stack]]
            if o not in orders:
                orders.append(o)
        for o in orders:
            jobs.append((seed, o))
        kept += 1
        seed += 1
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("-n", "--layouts", type=int, default=20)
    ap.add_argument("--orders", type=int, default=2, help="instructions per layout (counterfactual pairs)")
    ap.add_argument("--kind", default="stack3", choices=["stack2", "stack3"])
    ap.add_argument("--split", default="val", choices=["val", "test"], help="val=50M, test=60M seed range")
    ap.add_argument("--seed", type=int, default=None, help="override split start seed")
    ap.add_argument("--n-action-steps", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="parallel eval workers on GPU (2-3 fit on 8 GB in fp16)")
    ap.add_argument("--video", type=int, default=0, help="save the first N episodes as mp4 next to the json")
    ap.add_argument("--out", default="", help="output directory for json/videos (default: checkpoint parent)")
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--expert-stages", type=int, default=0,
        help="the expert builds this many tower levels first, then the policy takes over",
    )
    ap.add_argument("--runner-opts", default="", help="CoTinyRunner options, e.g. n_samples=5,agg=medoid")
    args = ap.parse_args()
    start_seed = args.seed if args.seed is not None else SPLIT_SEEDS[args.split]
    max_steps = args.max_steps or (300 if args.kind == "stack2" else 450)
    n_stack = int(args.kind[-1])

    from motoman_vla.cotiny import CoTinyRunner, parse_runner_opts, summarize_latencies

    ckpt = args.policy[len("cotiny:"):] if args.policy.startswith("cotiny:") else args.policy
    opts = parse_runner_opts(args.runner_opts)
    out_dir = Path(args.out) if args.out else Path(ckpt).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"stack_eval_{args.kind}{('_' + args.tag) if args.tag else ''}"

    env = MotomanShelfEnv()
    jobs = _collect_jobs(env, start_seed, args.layouts, args.orders, args.kind)
    results, all_latencies, t0 = [], [], time.time()

    if args.workers <= 1:
        runner = CoTinyRunner(ckpt, n_action_steps=min(args.n_action_steps, 8), **opts)
        for idx, (seed, o) in enumerate(jobs):
            frames = [] if idx < args.video else None
            r = run_policy(env, runner, seed, args.kind, o, max_steps, frames, args.expert_stages)
            if r is None:
                print(f"  seed={seed} order={o}: expert prefix failed, skipped", flush=True)
                continue
            results.append(r)
            if frames:
                import imageio.v2 as imageio
                imageio.mimsave(out_dir / f"{tag}_{len(results) - 1}.mp4", frames, fps=C.FPS)
            print(
                f"[{len(results)}/{len(jobs)}] seed={seed} {r['instruction']!r}: success={r['success']} stage={r['stage']} "
                f"first_lift={r['first_lift']} grounded={r['grounded']} empty_closes={r['empty_closes']} "
                f"({time.time() - t0:.0f}s)" + (f" failure={r['failure']}" if r["failure"] else ""),
                flush=True,
            )
        all_latencies = list(runner.latencies_ms)
        env.close()
    else:
        env.close()
        w_jobs = [(i, seed, args.kind, o, max_steps, args.expert_stages, i < args.video) for i, (seed, o) in enumerate(jobs)]
        collected = []
        with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init, initargs=(ckpt, args.n_action_steps, opts)) as pool:
            for idx, seed, o, r, lats, frames in pool.imap_unordered(_worker_run, w_jobs):
                all_latencies.extend(lats)
                if r is None:
                    print(f"  seed={seed} order={o}: expert prefix failed, skipped", flush=True)
                    continue
                collected.append((idx, r))
                if frames:
                    import imageio.v2 as imageio
                    imageio.mimsave(out_dir / f"{tag}_{idx}.mp4", frames, fps=C.FPS)
                print(
                    f"[{len(collected)}/{len(jobs)}] seed={seed} {r['instruction']!r}: success={r['success']} stage={r['stage']} "
                    f"first_lift={r['first_lift']} grounded={r['grounded']} empty_closes={r['empty_closes']} "
                    f"({time.time() - t0:.0f}s)" + (f" failure={r['failure']}" if r["failure"] else ""),
                    flush=True,
                )
        results = [r for _, r in sorted(collected, key=lambda x: x[0])]

    by_seed = defaultdict(list)
    for r in results:
        by_seed[r["seed"]].append(r)
    cf = [
        len({x["first_lift"] for x in rs}) > 1 for rs in by_seed.values()
        if len({x["order"][1] for x in rs}) > 1 and all(x["first_lift"] is not None for x in rs)
    ]
    n = len(results)
    n_succ = sum(r["success"] for r in results)
    n_lift = sum(r["first_lift"] is not None for r in results)
    n_grnd = sum(r["grounded"] for r in results)
    summary = {
        "policy": args.policy, "kind": args.kind, "split": args.split, "start_seed": start_seed,
        "episodes": n, "n_action_steps": args.n_action_steps, "workers": args.workers,
        "runner_opts": args.runner_opts, "expert_stages": args.expert_stages,
        "success": n_succ / n, "success_ci95": wilson_ci(n_succ, n),
        "mean_stage": float(np.mean([r["stage"] for r in results])),
        "stage_hist": {s: sum(r["stage"] == s for r in results) for s in range(n_stack)},
        "lifted_any": n_lift / n, "lifted_any_ci95": wilson_ci(n_lift, n),
        "grounded": n_grnd / n, "grounded_ci95": wilson_ci(n_grnd, n),
        "cf_pairs": len(cf), "cf_differs": (sum(cf) / len(cf)) if cf else None,
        "empty_closes_per_ep": float(np.mean([r["empty_closes"] for r in results])),
        "latency_ms": summarize_latencies(all_latencies),
        "failures": dict(Counter(r["failure"] for r in results if r["failure"])),
        "episodes_detail": results,
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, indent=1))


if __name__ == "__main__":
    main()
