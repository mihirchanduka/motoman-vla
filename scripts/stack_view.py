from __future__ import annotations

import argparse
import os
import sys
import threading
import time

if "cuda" not in " ".join(sys.argv):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco
import mujoco.viewer
import numpy as np
import torch

from motoman_vla import config as C
from motoman_vla.dagger import DivergenceGate
from motoman_vla.env import MotomanShelfEnv
from motoman_vla.state_expert import StackStateExpert

DEFAULT = "outputs/cotiny_dagger/round5_train/last"


def set_text(viewer, top: str, bottom: str, right: str = "") -> None:
    try:
        viewer.set_texts([
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, top, ""),
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, bottom, ""),
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT, right, ""),
        ])
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=DEFAULT)
    ap.add_argument("--device", default="cpu", help="cpu keeps the GPU free for training")
    ap.add_argument("--threads", type=int, default=6, help="torch CPU threads")
    ap.add_argument("--kind", default="stack3", choices=["stack2", "stack3"])
    ap.add_argument("--seed", type=int, default=90_000_000, help="first layout (held out from training)")
    ap.add_argument("--replan", type=int, default=0, help="actions executed per chunk (default 25 on cpu, 10 on cuda)")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--takeover", action="store_true", help="expert takes over when the DAgger gate fires")
    ap.add_argument("--pairs", type=int, default=0,
                    help="replay the counterfactual grounding test: N layouts from --seed, each with orders "
                         "[0,1,2] and [1,0,2] (same scene, different first cube), then stop")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.replan = args.replan or (8 if args.device == "cpu" else 4)

    ckpt = args.policy[len("cotiny:"):] if args.policy.startswith("cotiny:") else args.policy
    print(f"loading {ckpt} on {args.device} ...", flush=True)
    env = MotomanShelfEnv(cameras=C.POLICY_CAMERAS)
    from motoman_vla.cotiny import CoTinyRunner
    cotiny = True
    policy = CoTinyRunner(ckpt, device=args.device, n_action_steps=min(args.replan, 8))
    rng = np.random.default_rng(0)
    n_stack = int(args.kind[-1])

    with mujoco.viewer.launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0.06, 0.80, 1.32]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 140, -28
        state = {"top": "", "bottom": "", "right": ""}
        sub = {"k": 0}

        def on_substep(e):
            sub["k"] += 1
            if sub["k"] % 5 == 0 and viewer.is_running():
                viewer.sync()
                time.sleep(max(0.0, 5 * e.m.opt.timestep / args.speed - 0.001))

        seed = args.seed
        queue: list = []
        layouts_done = 0
        while viewer.is_running():
            if not queue:
                if args.pairs and layouts_done >= args.pairs:
                    break
                env.reset(seed=seed, task_kind=args.kind)
                pl = StackStateExpert(env, rng=np.random.default_rng(0)).make_plan()
                if pl is None or not pl.complete:
                    seed += 1
                    continue
                queue = [[0, 1, 2], [1, 0, 2]] if args.pairs else [[int(c) for c in rng.permutation(C.N_CUBES)[:n_stack]]]
                layouts_done += 1
            order = queue.pop(0)
            obs, info = env.reset(seed=seed, task_kind=args.kind, target=order)
            instr = info["instruction"]
            colors = env.task.cube_colors
            policy.reset()
            gate = DivergenceGate(env, np.random.default_rng(0), p_random=0.0, max_policy_steps=10 ** 9)
            flag, flag_t, expert, first_lift = None, None, None, None
            print(f"\n[layout {seed}] {instr!r}", flush=True)
            env.substep_callback = on_substep
            success = False
            for k in range(int(args.seconds * C.FPS)):
                if not viewer.is_running():
                    break
                who = "EXPERT (took over)" if expert else "VLA"
                if expert:
                    a = expert.act()
                else:

                    res = {}
                    th = threading.Thread(target=lambda: res.__setitem__("a", policy.act(obs, instr)), daemon=True)
                    t_think = time.time()
                    th.start()
                    while th.is_alive():
                        if time.time() - t_think > 0.2:
                            set_text(viewer, f'"{instr}"', f"{who}  {k / C.FPS:4.1f} s   thinking ... "
                                     f"{time.time() - t_think:.1f}s", state["right"])
                        if viewer.is_running():
                            viewer.sync()
                        th.join(0.05)
                    a = res.get("a")
                if a is None:
                    print("  expert found no plan", flush=True)
                    break
                obs, si = env.step(a)
                success = si["success"]
                if first_lift is None:
                    for i in range(C.N_CUBES):
                        if env.cube_grasped(i) and env.cube_pos(i)[2] > C.SHELF_FLOOR_Z + C.CUBE_HALF + 0.03:
                            first_lift = i
                            ok = "right cube" if i == order[1] else f"WRONG (should be {colors[order[1]]})"
                            print(f"  {k / C.FPS:4.1f}s first lift: {colors[i]} -> {ok}", flush=True)
                if expert is None:
                    f = gate.check(k)
                    if f and flag is None:
                        flag, flag_t = f, k / C.FPS
                        print(f"  {flag_t:4.1f}s DAgger gate: {flag}", flush=True)
                        if args.takeover:
                            expert = StackStateExpert(env, rng=np.random.default_rng(seed))
                lift = "-" if first_lift is None else f"{colors[first_lift]}" + (" (ok)" if first_lift == order[1] else " (wrong)")
                state["right"] = (f"stage {env.stack_stage()}/{n_stack - 1}\nfirst lift: {lift}\n"
                                  f"gate: {flag + f' @ {flag_t:.1f}s' if flag else 'ok'}")
                status = "SUCCESS" if success else f"{who}  {k / C.FPS:4.1f} s / {args.seconds:.0f} s"
                if cotiny and policy.last_text and not expert:
                    status += "\n" + policy.last_text.replace("\nAct:", "")
                set_text(viewer, f'"{instr}"', status, state["right"])
                if success:
                    break
            env.substep_callback = None
            print(f"  -> {'SUCCESS' if success else 'failed'} (stage {env.stack_stage()}/{n_stack - 1})", flush=True)
            for _ in range(20):
                if viewer.is_running():
                    viewer.sync()
                    time.sleep(0.1)
            if not queue:
                seed += 1


if __name__ == "__main__":
    main()
