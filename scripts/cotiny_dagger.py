from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from motoman_vla import config as C
from motoman_vla.labels import colors_of, plan_text, think_labels
from cotiny_drop_idle import keep_mask

CAMS = ["right_cam", "wrist_cam"]
PY = sys.executable


class Watcher:
    def __init__(self, env, rnd: int, speed: float = 1.0):
        import mujoco
        import mujoco.viewer

        self.mj, self.env, self.rnd, self.speed = mujoco, env, rnd, speed
        self.human, self.ep, self.k_sub = False, "", 0
        self.viewer = mujoco.viewer.launch_passive(
            env.m, env.d, show_left_ui=False, show_right_ui=False, key_callback=self._key
        )
        self.viewer.cam.lookat[:] = [0.06, 0.80, 1.32]
        self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 1.4, 140, -28
        env.substep_callback = self._substep
        self.texts = ("", "", "")

    def _key(self, keycode):
        if keycode == 32:
            self.human = True

    def alive(self):
        return self.viewer.is_running()

    def _substep(self, env):
        self.k_sub += 1
        if self.k_sub % 5 == 0 and self.alive():
            self._apply_text()
            self.viewer.sync()
            time.sleep(max(0.0, 5 * env.m.opt.timestep / self.speed - 0.001))

    def _apply_text(self):
        mj = self.mj
        top, bottom, right = self.texts
        try:
            self.viewer.set_texts([
                (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT, top, ""),
                (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_BOTTOMLEFT, bottom, ""),
                (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPRIGHT, right, ""),
            ])
        except Exception:
            pass

    def new_episode(self, desc: str):
        self.ep, self.human = desc, False

    def hook(self, who, k, info):
        if not self.alive():
            return False
        if who == "policy":
            gate = info.get("gate")
            bottom = f"VLA acting  {k / C.FPS:4.1f} s     [SPACE] = take over"
            right = f"gate: {gate or 'ok'}"
            if info.get("success"):
                bottom = "VLA SUCCEEDED on its own"
        else:
            bottom = f"EXPERT (took over: {info.get('trigger')})  {k / C.FPS:4.1f} s   phase: {info.get('phase')}"
            right = "recording expert labels"
        self.texts = (f"DAgger round {self.rnd}  {self.ep}\n\"{info['instruction']}\"", bottom, right)
        take = who == "policy" and self.human
        self.human = False if take else self.human
        return take

    def close(self):
        self.env.substep_callback = None
        if self.alive():
            self.viewer.close()


def jpeg(img: np.ndarray, size: int) -> bytes:
    b = io.BytesIO()
    Image.fromarray(img).resize((size, size), Image.BILINEAR).save(b, format="JPEG", quality=90)
    return b.getvalue()


def to_cache(r: dict, rnd: int, agg: Path, size: int) -> dict | None:
    s = np.stack([f["state"] for f in r["frames"]]).astype(np.float32)
    a = np.stack([f["action"] for f in r["frames"]]).astype(np.float32)
    c = colors_of(r["instruction"])
    wrong = None
    if r.get("held_at_trigger") is not None and not r.get("held_ok_at_trigger", True):
        o = r["order"]
        wrong = c[o.index(r["held_at_trigger"])] if r["held_at_trigger"] in o else "wrong"
    think = think_labels(a[:, 7], c, r.get("stage_at_trigger") or 0, wrong)
    idx = np.flatnonzero(keep_mask(s, a, 0.01, 0.003, 3))
    if len(idx) < 2:
        return None
    arrs = {"state": s[idx], "action": a[idx]}
    for cam in CAMS:
        frames = [jpeg(r["frames"][t]["images"][cam], size) for t in idx]
        arrs[f"{cam}_off"] = np.cumsum([0] + [len(b) for b in frames]).astype(np.int64)
        arrs[f"{cam}_jpg"] = np.frombuffer(b"".join(frames), np.uint8)
    name = f"cdagger_r{rnd}_ep{r['episode']:04d}.npz"
    np.savez(agg / name, **arrs)
    return {"episode": f"r{rnd}_{r['episode']}", "file": name, "frames": int(len(idx)), "instruction": r["instruction"],
            "colors": c, "plan": plan_text(c), "think": [think[t] for t in idx], "mode": f"dagger_cotiny_r{rnd}",
            "trigger": r["trigger"], "seed": r["seed"], "order": r["order"]}


def collect_episodes(args, rnd: int, policy_dir: str, agg: Path) -> dict:
    from motoman_vla.cotiny import CoTinyRunner, parse_runner_opts
    from motoman_vla.dagger import run_dagger_episode
    from motoman_vla.env import MotomanShelfEnv

    out = Path(args.out)
    prog = out / f"round{rnd}_progress.jsonl"
    done = [json.loads(l) for l in prog.read_text().splitlines()] if prog.exists() else []
    todo = [i for i in range(args.episodes) if i not in {d["episode"] for d in done}]
    env = MotomanShelfEnv()
    opts = parse_runner_opts(args.runner_opts)
    runner = CoTinyRunner(policy_dir, device=args.device, n_action_steps=args.n_action_steps, **opts)
    watcher = Watcher(env, rnd, args.watch_speed) if args.watch else None
    t0 = time.time()
    with open(prog, "a") as pf:
        for n, i in enumerate(todo):
            rng = np.random.default_rng([args.seed, rnd, i])
            seed = 30_000_000 + 100_000 * rnd + i
            order = [int(c) for c in rng.permutation(C.N_CUBES)[:3]]
            hook = None
            if watcher and watcher.alive():
                watcher.new_episode(f"episode {i + 1}/{args.episodes}")
                hook = watcher.hook
            xs = args.expert_stages if rng.random() < args.expert_frac else 0
            r = run_dagger_episode(env, runner, seed, "stack3", order, rng, p_random=args.p_random,
                                   max_policy_steps=args.max_policy_steps, hook=hook, expert_stages=xs)
            r["episode"] = i
            entry = to_cache(r, rnd, agg, args.size) if r["reason"] == "ok" else None
            if entry:
                ip = agg / "index.json"
                index = json.loads(ip.read_text())
                index.append(entry)
                tmp = ip.with_suffix(".tmp")
                tmp.write_text(json.dumps(index))
                os.replace(tmp, ip)
            rec = {k: v for k, v in r.items() if k != "frames"}
            rec["kept_frames"] = entry["frames"] if entry else 0
            pf.write(json.dumps(rec) + "\n")
            pf.flush()
            done.append(rec)
            print(f"  r{rnd} [{len(done)}/{args.episodes}] seed={seed} {'(expert placed 1st) ' if xs else ''}trigger={r['trigger']} at {r['k_trigger']} "
                  f"stage={r.get('stage_at_trigger')} -> {r['reason']} kept={rec['kept_frames']} "
                  f"({(time.time() - t0) / (n + 1):.0f}s/ep)", flush=True)
    if watcher:
        watcher.close()

    import gc

    import torch
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    plannable = [d for d in done if d["reason"] not in ("unplannable", "prefix_failed")]
    pre = [d for d in plannable if d.get("expert_stages")]
    summary = {"round": rnd, "policy": policy_dir, "episodes": len(done), "plannable": len(plannable),
               "policy_success": sum(d["policy_success"] for d in plannable),
               "triggers": dict(Counter(d["trigger"] for d in plannable if d["trigger"])),
               "stage_at_trigger": dict(Counter(str(d.get("stage_at_trigger")) for d in plannable if d["trigger"])),
               "expert_prefix_episodes": len(pre), "policy_success_after_prefix": sum(d["policy_success"] for d in pre),
               "kept_episodes": sum(d["kept_frames"] > 0 for d in done), "kept_frames": sum(d["kept_frames"] for d in done)}
    (out / f"round{rnd}_episodes.json").write_text(json.dumps({"summary": summary, "episodes": done}, indent=1))
    return summary


def train(args, rnd: int, init: str, agg: Path) -> str:
    out = Path(args.out) / f"round{rnd}_train"
    if (out / "last").exists() and (out / "last").resolve().name == f"step_{args.train_steps:06d}":
        return str(out / "last")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-u", str(REPO / "scripts" / "cotiny_train.py"), "--data", str(agg), "--out", str(out), "--steps", str(args.train_steps),
           "--batch", "8", "--accum", "1", "--head", "flow", "--init-lora", init, "--init-head", init,
           "--lr", str(args.lr), "--head-lr-mult", "3", "--warmup", "100", "--dagger-weight", str(args.dagger_weight)]
    with open(out / "train.log", "w") as f:
        subprocess.run(cmd, cwd=REPO, check=True, stdout=f, stderr=f)
    return str(out / "last")


def evaluate(args, rnd: int, ckpt: str) -> dict:
    res = {}
    runs = [(f"cdagger_r{rnd}", args.eval_layouts, 0, "")]
    if args.eval_expert_stages:
        runs.append((f"cdagger_r{rnd}_x{args.eval_expert_stages}", args.eval_x_layouts, args.eval_expert_stages, "_x"))
    for tag, n, xs, suffix in runs:
        if (Path(ckpt).parent / f"stack_eval_stack3_{tag}.json").exists():
            s = json.loads((Path(ckpt).parent / f"stack_eval_stack3_{tag}.json").read_text())
        else:
            with open(Path(args.out) / f"round{rnd}_eval{suffix}.log", "w") as f:
                subprocess.run([PY, str(REPO / "scripts" / "stack_eval.py"), "--policy", f"cotiny:{ckpt}", "-n", str(n),
                                "--kind", "stack3", "--n-action-steps", str(args.n_action_steps), "--video", "2",
                                "--expert-stages", str(xs), "--runner-opts", args.runner_opts, "--tag", tag],
                               cwd=REPO, check=True, stdout=f, stderr=f)
            s = json.loads((Path(ckpt).parent / f"stack_eval_stack3_{tag}.json").read_text())
        s = {k: v for k, v in s.items() if k != "episodes_detail"}
        if xs:
            res["second_cube"] = s
        else:
            res.update(s)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="CoTiny checkpoint dir to start from")
    ap.add_argument("--base", default="data/cotiny_stack3_noidle")
    ap.add_argument("--agg", default="data/cotiny_stack3_cdagger")
    ap.add_argument("--out", default="outputs/cotiny_dagger")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--train-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--dagger-weight", type=float, default=3.0)
    ap.add_argument("--p-random", type=float, default=0.005)
    ap.add_argument("--max-policy-steps", type=int, default=420)
    ap.add_argument("--n-action-steps", type=int, default=8)
    ap.add_argument("--eval-layouts", type=int, default=10)
    ap.add_argument("--expert-stages", type=int, default=0,
                    help="expert places this many cubes before the policy takes over (aims corrections at later cubes)")
    ap.add_argument("--expert-frac", type=float, default=1.0, help="fraction of episodes that get the expert prefix")
    ap.add_argument("--eval-expert-stages", type=int, default=0, help="also eval starting after this many expert-placed cubes")
    ap.add_argument("--eval-x-layouts", type=int, default=10)
    ap.add_argument("--runner-opts", default="", help="CoTiny inference options for the evals (stack_eval.py --runner-opts)")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--device", default="cuda", help="inference device (cpu only for smoke tests)")
    ap.add_argument("--watch-speed", type=float, default=1.0)
    args = ap.parse_args()
    out, agg = Path(args.out), Path(args.agg)
    out.mkdir(parents=True, exist_ok=True)
    if not agg.exists():
        print(f"copying {args.base} -> {agg} (hard links)", flush=True)
        shutil.copytree(args.base, agg, copy_function=os.link)
        (agg / "index.json").unlink()
        shutil.copy(Path(args.base) / "index.json", agg / "index.json")
    sp = out / "state.json"
    state = json.loads(sp.read_text()) if sp.exists() else {"round": 1, "step": "collect", "policy": args.init, "history": []}

    def save():
        sp.write_text(json.dumps(state, indent=1))

    while state["round"] <= args.rounds:
        rnd = state["round"]
        if state["step"] == "collect":
            print(f"== round {rnd}: collecting episodes with {state['policy']} ({time.ctime()})", flush=True)
            state["last_collect"] = collect_episodes(args, rnd, state["policy"], agg)
            print(f"   {json.dumps(state['last_collect'])}", flush=True)
            state["step"] = "train"
            save()
        if state["step"] == "train":
            print(f"== round {rnd}: training {args.train_steps} steps from {state['policy']} ({time.ctime()})", flush=True)
            state["policy"] = train(args, rnd, state["policy"], agg)
            state["step"] = "eval"
            save()
        if state["step"] == "eval":
            print(f"== round {rnd}: eval {state['policy']} ({time.ctime()})", flush=True)
            state["last_eval"] = evaluate(args, rnd, state["policy"])
            print(f"   {json.dumps(state['last_eval'])}", flush=True)
            state["step"] = "next"
            save()
        state["history"].append({"round": rnd, "collect": state.pop("last_collect", None),
                                 "eval": state.pop("last_eval", None), "policy": state["policy"]})
        state["round"], state["step"] = rnd + 1, "collect"
        save()
    print("CoTiny DAgger done:", json.dumps(state["history"], indent=1), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
