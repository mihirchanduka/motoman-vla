from __future__ import annotations

from collections import deque

import numpy as np

from . import config as C
from .env import MotomanShelfEnv
from .state_expert import StackStateExpert

HALF = C.CUBE_HALF


class DivergenceGate:
    def __init__(self, env: MotomanShelfEnv, rng: np.random.Generator, p_random: float = 0.005,
                 stall_steps: int = 20, max_policy_steps: int = 420):
        self.env, self.rng = env, rng
        self.p_random, self.stall_steps, self.max_policy_steps = p_random, stall_steps, max_policy_steps
        self.reset()

    def reset(self):
        self.best_stage = 0
        self.empty_count = 0
        self.ee_hist = deque(maxlen=self.stall_steps)
        self.rest_z = {i: self.env.cube_pos(i)[2] for i in range(C.N_CUBES)}
        self.last_held = None

    def released_stage(self) -> int:
        o, k = self.env.task.order, 0
        while k + 1 < len(o) and self.env.cube_on(o[k + 1], o[k]) and not self.env.cube_grasped(o[k + 1]):
            k += 1
        return k

    def allowed(self) -> set[int]:
        env, o = self.env, self.env.task.order
        done = env.stack_stage()
        if done >= len(o) - 1:
            return {o[-1]}
        base, nxt = o[done], o[done + 1]
        ok = {nxt}
        for j in range(C.N_CUBES):
            for under in (nxt, base):
                d = env.cube_pos(j) - env.cube_pos(under)
                if j != under and np.linalg.norm(d[:2]) < 0.035 and 0.03 < d[2] < 0.07:
                    ok.add(j)
        if done >= 1:
            ok.add(o[done])
        return ok

    def check(self, k: int) -> str | None:
        env = self.env
        stage = self.released_stage()
        if stage < self.best_stage:
            return "tower_knocked"
        self.best_stage = max(self.best_stage, stage)
        ok = self.allowed()
        held = next((i for i in range(C.N_CUBES) if env.cube_grasped(i)), None)
        ee = env.ee_pos()
        if held is not None and held not in ok and env.cube_pos(held)[2] > self.rest_z[held] + 0.015:
            return "wrong_grasp"
        if self.last_held is not None and held is None and self.last_held in ok:
            p = env.cube_pos(self.last_held)
            tower_top = env.cube_pos(env.task.order[max(0, stage)])
            if np.linalg.norm(p[:2] - tower_top[:2]) > 0.03 and env.target_grip > 0.5:
                return "dropped"
        self.last_held = held
        g = env.gripper_pos()
        self.empty_count = self.empty_count + 1 if (g > 0.85 and held is None) else 0
        if self.empty_count >= 2:
            return "empty_close"
        if held is None and env.target_grip > 0.5 and 0.15 < g < 0.85:

            if min(np.linalg.norm(ee - (env.cube_pos(i) + [0, 0, 0.004])) for i in ok) > 0.02:
                return "bad_close"
        if held is None and env.target_grip < 0.5:
            for j in range(C.N_CUBES):
                if j in ok:
                    continue
                c = env.cube_pos(j)
                if np.linalg.norm(ee[:2] - c[:2]) < 0.03 and ee[2] < c[2] + HALF + 0.03:
                    return "wrong_approach"
        self.ee_hist.append(ee)
        if len(self.ee_hist) == self.stall_steps and \
                np.linalg.norm(np.ptp(np.array(self.ee_hist), axis=0)) < 0.01 and not env.success():
            return "stall"
        if self.rng.random() < self.p_random:
            return "random"
        if k + 1 >= self.max_policy_steps:
            return "timeout"
        return None


def expert_prefix(env: MotomanShelfEnv, obs: dict, stages: int, rng: np.random.Generator, extra=(0, 15),
                  max_steps: int = 400, hook=None):

    gate = DivergenceGate(env, rng)
    ex = StackStateExpert(env, rng=np.random.default_rng(rng.integers(1 << 31)), dwell=(0.0, 0.0))
    after, stable, tail = None, 0, int(rng.integers(extra[0], extra[1] + 1))
    for k in range(max_steps):
        a = ex.act()
        if a is None:
            return None, k
        obs, _ = env.step(a)
        if hook:
            hook("expert", k, {"phase": "prefix " + ex.phase})

        clear = (gate.released_stage() >= stages and env.gripper_pos() < 0.1 and env.target_grip < 0.5
                 and not any(env.cube_grasped(i) for i in range(C.N_CUBES)))
        stable = stable + 1 if clear else 0
        if after is None and stable >= 5:
            after = k
        if after is not None and k - after >= tail:
            if gate.released_stage() < stages:
                return None, k + 1
            return obs, k + 1
    return None, max_steps


def run_dagger_episode(env: MotomanShelfEnv, policy, seed: int, kind: str, order, rng: np.random.Generator,
                       p_random: float = 0.005, max_policy_steps: int = 420, max_expert_steps: int = 500,
                       settle_steps: int = 10, hook=None, expert_stages: int = 0) -> dict:

    obs, info = env.reset(seed=seed, task_kind=kind, target=order)
    instr = info["instruction"]
    out = {"seed": seed, "order": list(env.task.order), "instruction": instr, "frames": [], "trigger": None,
           "k_trigger": None, "policy_success": False, "success": False}
    pl = StackStateExpert(env, rng=np.random.default_rng(0)).make_plan()
    if pl is None or not pl.complete:
        return {**out, "reason": "unplannable"}
    out["expert_stages"] = expert_stages
    if expert_stages:
        obs, out["prefix_steps"] = expert_prefix(env, obs, expert_stages, rng, hook=hook)
        if obs is None:
            return {**out, "reason": "prefix_failed"}
    policy.reset()
    gate = DivergenceGate(env, rng, p_random=p_random, max_policy_steps=max_policy_steps)
    trigger = None
    for k in range(max_policy_steps):
        obs, si = env.step(policy.act(obs, instr))
        if si["success"]:
            if hook:
                hook("policy", k, {"instruction": instr, "success": True})
            return {**out, "policy_success": True, "success": True, "reason": "policy_success", "k_trigger": k}
        trigger = gate.check(k)
        if hook and hook("policy", k, {"instruction": instr, "gate": trigger}):
            trigger = "human"
        if trigger:
            break
    held = next((i for i in range(C.N_CUBES) if env.cube_grasped(i)), None)
    out.update(trigger=trigger, k_trigger=k + 1, stage_at_trigger=env.stack_stage(),
               held_at_trigger=held, held_ok_at_trigger=held is None or held in gate.allowed())
    ex = StackStateExpert(env, rng=np.random.default_rng(rng.integers(1 << 31)))
    frames, done_k = [], None
    for j in range(max_expert_steps):
        a = ex.act()
        if a is None:
            return {**out, "reason": f"expert_no_plan/stage{env.stack_stage()}"}
        frames.append({"state": obs["state"], "images": obs["images"], "action": a.astype(np.float32)})
        obs, si = env.step(a)
        if hook:
            hook("expert", j, {"instruction": instr, "trigger": trigger, "phase": ex.phase})
        if done_k is None and si["success"] and ex.phase == "idle":
            done_k = j
        if done_k is not None and j >= done_k + settle_steps:
            break
    if done_k is None:
        return {**out, "reason": f"expert_timeout/stage{env.stack_stage()}"}
    return {**out, "success": True, "reason": "ok", "frames": frames, "replans": [r for _, r in ex.replans]}


class ScriptedLearner:
    def __init__(self, env, make):
        self.env, self.make, self.ex = env, make, None

    def reset(self):
        self.ex = self.make(self.env)

    def act(self, obs, instruction):
        a = self.ex.act()
        return a if a is not None else np.r_[self.env.target_q, self.env.target_grip]
