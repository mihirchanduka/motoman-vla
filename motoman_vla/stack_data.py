from __future__ import annotations

import numpy as np

from . import config as C
from .env import MotomanShelfEnv
from .state_expert import StackStateExpert, ou_noise

MODES = ("clean", "burst", "miss", "wrong", "takeover")


class MissExpert(StackStateExpert):
    def __init__(self, env, rng, kind: str, dist: float):
        super().__init__(env, rng=rng)
        self.kind, self.dist = kind, dist

    def make_plan(self):
        pl = super().make_plan()
        if pl is None:
            return None
        for s in pl.segs:
            if s.phase in ("descend", "dwell", "close"):
                if self.kind == "high":
                    off = np.array([0, 0, self.dist])
                else:
                    a = s.R1[:, 2] * [1, 1, 0]
                    off = -self.dist * a / max(np.linalg.norm(a), 1e-6)
                s.p1 = s.p1 + off
                if s.phase != "descend":
                    s.p0 = s.p0 + off
        return pl


def run_stack_episode(env: MotomanShelfEnv, seed: int, kind: str, mode: str, order=None, render=True,
                      settle_steps: int = 10, max_steps: int | None = None, burst_sigma: float = 0.04,
                      learner_sigma: float = 0.08) -> dict:

    assert mode in MODES, mode
    max_steps = max_steps or (450 if kind == "stack2" else 650)
    obs, info = env.reset(seed=seed, task_kind=kind, target=order)
    instruction, true_order = info["instruction"], list(env.task.order)
    rng = np.random.default_rng([seed, MODES.index(mode), *true_order])
    out = {"instruction": instruction, "mode": mode, "order": true_order, "frames": [], "record_from": 0}

    check = StackStateExpert(env, rng=np.random.default_rng(rng.integers(1 << 31))).make_plan()
    if check is None or not check.complete:
        return {**out, "success": False, "reason": "unplannable"}
    ex = StackStateExpert(env, rng=np.random.default_rng(rng.integers(1 << 31)))

    prefix, switch_at, prefix_noise = None, None, False
    if mode == "miss":
        prefix = MissExpert(env, np.random.default_rng(rng.integers(1 << 31)),
                            kind=str(rng.choice(["high", "short"])), dist=float(rng.uniform(0.04, 0.07)))
        out["miss"] = (prefix.kind, round(prefix.dist, 3))
    elif mode == "wrong":

        n = len(true_order)
        wrong = [i for i in range(C.N_CUBES) if i != true_order[1]]
        w = int(rng.choice(wrong))
        fake = [true_order[0], w] if w != true_order[0] else [true_order[1], w]
        env.task.order = fake + [i for i in true_order if i not in fake][: n - 2]
        prefix = StackStateExpert(env, rng=np.random.default_rng(rng.integers(1 << 31)))
        out["wrong_cube"] = w
    elif mode == "takeover":
        prefix = StackStateExpert(env, rng=np.random.default_rng(rng.integers(1 << 31)))
        switch_at, prefix_noise = int(rng.integers(20, 51)), True

    noise = np.zeros((max_steps, 7))
    if mode == "burst":
        for _ in range(int(rng.integers(1, 3))):
            t0, dur = int(rng.integers(10, max_steps // 2)), int(rng.integers(8, 21))
            noise[t0: t0 + dur] = ou_noise(rng, dur, 7, burst_sigma, theta=0.15)[: max_steps - t0]
    elif prefix_noise:
        noise[:] = ou_noise(rng, max_steps, 7, learner_sigma, theta=0.1)

    frames, done_k = [], None
    for k in range(max_steps):
        acting_prefix = prefix is not None
        if acting_prefix:
            a = prefix.act()
            ph = prefix.phase
            if (mode == "miss" and ph == "lift") or (mode == "wrong" and ph == "carry") or \
                    (switch_at is not None and k >= switch_at) or a is None:
                if mode == "wrong" and a is not None and prefix.held() is None:
                    return {**out, "success": False, "reason": "wrong_not_held"}
                if mode == "miss" and prefix.held() is not None:
                    return {**out, "success": False, "reason": "miss_caught"}
                env.task.order = true_order
                prefix, acting_prefix = None, False
                out["record_from"] = k
        if not acting_prefix:
            a = ex.act()
            if a is None:
                return {**out, "success": False, "reason": f"no_plan/stage{env.stack_stage()}"}
        label = a.astype(np.float32)
        frames.append({"state": obs["state"], "images": obs["images"], "action": label} if not acting_prefix else None)
        exec_a = a.copy()
        if mode == "burst" or (prefix_noise and acting_prefix):
            exec_a[:7] += noise[k]
        obs, si = env.step(exec_a, render=render)
        if obs is None:
            obs = {"state": env.state(), "images": {}}
        if done_k is None and si["success"] and ex.phase == "idle":
            done_k = k
        if done_k is not None and k >= done_k + settle_steps:
            break
    out["frames"] = frames[out["record_from"]:]
    if done_k is None:
        return {**out, "success": False, "reason": f"timeout/stage{env.stack_stage()}", "frames": []}
    out.update(success=True, reason="ok", replans=[r for _, r in ex.replans], steps=len(frames))
    return out
