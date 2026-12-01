from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np

from motoman_vla import config as C
from motoman_vla.env import MotomanShelfEnv
from motoman_vla.state_expert import StackStateExpert, ou_noise

ALL = ["clean", "ou", "push", "drop", "miss", "wrong", "takeover"]


class HighGraspExpert(StackStateExpert):
    def make_plan(self):
        pl = super().make_plan()
        if pl is not None:
            for s in pl.segs:
                if s.phase in ("descend", "dwell", "close"):
                    s.p1 = s.p1 + [0, 0, 0.06]
                    if s.phase != "descend":
                        s.p0 = s.p0 + [0, 0, 0.06]
        return pl


def run(env, seed, kind, scenario, max_steps, frames=None, on_step=None):
    obs, info = env.reset(seed=seed, task_kind=kind)
    rng = np.random.default_rng(seed + 1000)
    pl = StackStateExpert(env, rng=np.random.default_rng(seed)).make_plan()
    if pl is None or not pl.complete:
        return {"seed": seed, "ok": None, "reason": "unplannable", "steps": 0, "stage": 0, "replans": []}
    ex = StackStateExpert(env, rng=np.random.default_rng(seed))
    prefix, switch_at = None, None
    if scenario == "miss":
        prefix = HighGraspExpert(env, rng=np.random.default_rng(seed))
    elif scenario == "wrong":
        wrong = [i for i in range(C.N_CUBES) if i not in env.task.order[:2]] or [env.task.order[0]]
        saved = env.task.order
        env.task.order = [saved[0], wrong[0]] + saved[2:]
        prefix = StackStateExpert(env, rng=np.random.default_rng(seed))
        prefix._true_order = saved
    elif scenario == "takeover":
        prefix = StackStateExpert(env, rng=np.random.default_rng(seed))
        switch_at = int(rng.integers(20, 50))
    noise = ou_noise(rng, max_steps, 7, 0.02 if scenario == "ou" else 0.08, theta=0.1)
    pushed = dropped = False
    drop_left, carry_steps = 0, 0
    ok, reason = False, "timeout"
    for k in range(max_steps):

        if prefix is not None:
            a = prefix.act()
            ph = prefix.phase
            done = (scenario == "miss" and ph == "lift") or (scenario == "wrong" and ph == "carry") or \
                   (switch_at is not None and k >= switch_at) or a is None
            if done:
                if scenario == "wrong":
                    env.task.order = prefix._true_order
                prefix = None
                a = ex.act()
        else:
            a = ex.act()
        if a is None:
            reason = "no_plan"
            break
        exec_a = a.copy()
        if scenario == "ou" or (scenario == "takeover" and prefix is not None):
            exec_a[:7] += noise[k]

        if scenario == "push" and not pushed and ex.phase == "approach" and ex.since_replan == 8:
            i = ex.plan.segs[0].watch[0] if ex.plan.segs[0].watch else env.task.order[1]
            for _ in range(50):
                ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.04, 0.06)
                p = env.cube_pos(i)[:2] + r * np.array([np.cos(ang), np.sin(ang)])
                if C.SPAWN_X[0] < p[0] < C.SPAWN_X[1] and C.SPAWN_Y[0] < p[1] < C.SPAWN_Y[1] and all(
                        np.linalg.norm(p - env.cube_pos(j)[:2]) > 0.07 for j in range(C.N_CUBES) if j != i):
                    adr = env.cube_qadr[i]
                    env.d.qpos[adr: adr + 2] = p
                    env.d.qvel[env.cube_dadr[i]: env.cube_dadr[i] + 6] = 0
                    pushed = True
                    break
        if scenario == "drop" and not dropped and ex.phase == "carry":
            carry_steps += 1
            if carry_steps == 6:
                dropped, drop_left = True, 6
        if drop_left > 0:
            exec_a[7] = 0.0
            drop_left -= 1
        if on_step is not None:
            actor = prefix if prefix is not None else ex
            on_step(k, {"actor": "learner" if prefix is not None else "expert", "phase": actor.phase,
                        "instruction": info["instruction"],
                        "replans": list(ex.replans), "scenario": scenario})
        obs, si = env.step(exec_a, render=frames is not None)
        if frames is not None:
            frames.append(np.concatenate([obs["images"][c] for c in env.cameras], axis=1))
        if si["success"] and ex.phase == "idle":
            ok, reason = True, "ok"
            break
    return {"seed": seed, "ok": ok, "reason": reason, "steps": k + 1, "stage": env.stack_stage(),
            "replans": [r for _, r in ex.replans]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="stack2", choices=["stack2", "stack3"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--scenarios", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--video", default="", help="dir: save the first episode of each scenario as mp4")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    max_steps = args.max_steps or (450 if args.kind == "stack2" else 650)
    env = MotomanShelfEnv(cameras=["overview", "wrist_cam"] if args.video else [])
    summary = {}
    for sc in args.scenarios:
        t0, res = time.time(), []
        for s in range(args.seed0, args.seed0 + args.seeds):
            frames = [] if (args.video and s == args.seed0) else None
            r = run(env, s, args.kind, sc, max_steps, frames)
            res.append(r)
            if frames:
                import imageio.v2 as imageio
                Path(args.video).mkdir(parents=True, exist_ok=True)
                imageio.mimsave(f"{args.video}/{args.kind}_{sc}_seed{s}.mp4", frames, fps=C.FPS * 2)
        n_skip = sum(r["ok"] is None for r in res)
        res = [r for r in res if r["ok"] is not None]
        n_ok = sum(r["ok"] for r in res)
        reasons = collections.Counter(x for r in res for x in r["replans"])
        fails = collections.Counter(f"{r['reason']}/stage{r['stage']}" for r in res if not r["ok"])
        mean_t = np.mean([r["steps"] for r in res if r["ok"]]) / C.FPS if n_ok else float("nan")
        print(f"{sc:9s} {n_ok:3d}/{len(res)}  mean {mean_t:5.1f}s  replans/ep {sum(reasons.values()) / len(res):4.1f} "
              f"{dict(reasons)}  fails {dict(fails)}  [{n_skip} unplannable] ({time.time() - t0:.0f}s)", flush=True)
        summary[sc] = {"ok": n_ok, "n": len(res), "episodes": res}
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
