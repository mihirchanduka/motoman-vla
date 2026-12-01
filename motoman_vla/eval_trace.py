from __future__ import annotations

import numpy as np

from . import config as C
from .dagger import DivergenceGate

SETTLE = 15


class EvalTracer:
    def __init__(self, env):
        self.env = env
        self.gate = DivergenceGate(env, np.random.default_rng(0))
        self.events: list[dict] = []
        self.prev_cmd = env.target_grip
        self.held = None
        self.lifted: set[int] = set()
        self.prev_rel = self.gate.released_stage()
        self.was_empty = False
        self.pending: list[tuple[int, dict]] = []

    def _target_spot(self, stage):
        o = self.env.task.order
        return self.env.cube_pos(o[stage]) + np.array([0, 0, 2 * C.CUBE_HALF])

    def step(self, k: int):
        env, o = self.env, self.env.task.order
        stage = env.stack_stage()
        rel = self.gate.released_stage()
        held = next((i for i in range(C.N_CUBES) if env.cube_grasped(i)), None)
        cmd = env.target_grip
        ee = env.ee_pos()
        if cmd > 0.5 and self.prev_cmd <= 0.5:
            d = [np.linalg.norm(ee - env.cube_pos(i)) for i in range(C.N_CUBES)]
            self.events.append({"t": k, "ev": "grasp_try", "near": int(np.argmin(d)), "d": round(float(min(d)), 3),
                                "stage": stage})
        if held is not None and held not in self.lifted and env.cube_pos(held)[2] > self.gate.rest_z[held] + 0.03:
            self.lifted.add(held)
            self.events.append({"t": k, "ev": "lift", "cube": held, "ok": held in self.gate.allowed(), "stage": stage})
        if self.held is not None and held is None:
            i = self.held
            if i in o and o.index(i) >= 1:
                tgt = self._target_spot(o.index(i) - 1)
                p = env.cube_pos(i)
                e = {"t": k, "ev": "release", "cube": i, "cmd": "open" if cmd < 0.5 else "slip",
                     "dxy": round(float(np.linalg.norm(p[:2] - tgt[:2])), 3), "dz": round(float(p[2] - tgt[2]), 3),
                     "stage": stage}
                self.events.append(e)
                self.pending.append((k, e))
            self.lifted.discard(i)
        empty = held is None and env.gripper_pos() > 0.9
        if empty and not self.was_empty:
            self.events.append({"t": k, "ev": "empty", "stage": stage})
        self.was_empty = empty
        for t0, e in list(self.pending):
            if k - t0 >= SETTLE:
                self.pending.remove((t0, e))
                self._judge(e)

        if rel > self.prev_rel:
            self.events.append({"t": k, "ev": "place", "stage": rel})
        elif rel < self.prev_rel:
            self.events.append({"t": k, "ev": "knocked", "from": self.prev_rel, "to": rel, "regrasp": held is not None})
        self.prev_rel = rel
        self.held, self.prev_cmd = held, cmd

    def _judge(self, e):
        env, o = self.env, self.env.task.order
        i = e["cube"]
        under = o[o.index(i) - 1]
        if env.cube_on(i, under) or env.cube_grasped(i):
            e["outcome"] = "placed" if env.cube_on(i, under) else "regrasped"
        else:
            e["outcome"] = "missed" if e["dxy"] < 0.03 else "off_tower"

    def finish(self, success: bool) -> dict:
        for _, e in self.pending:
            self._judge(e)
        self.pending = []
        env, o = self.env, self.env.task.order
        stage = self.gate.released_stage()
        out = {"events": self.events, "failure": None}
        if success:
            return out
        if env.stack_stage() >= len(o) - 1:
            out["failure"] = "placed_no_release"
            return out
        nxt = o[stage + 1]
        last_place = max([x["t"] for x in self.events if x["ev"] == "place" and x["stage"] == stage], default=-1)
        after = [x for x in self.events if x["t"] > last_place]

        why = None
        for x in after:
            if x["ev"] == "knocked":
                why = "picked_tower_apart" if x["regrasp"] else "knocked_tower"
            elif x["ev"] == "lift" and not x["ok"]:
                why = "wrong_cube"
            elif x["ev"] == "release" and x["cube"] == nxt:
                if x["cmd"] == "slip":
                    why = "slipped"
                elif x.get("outcome") == "missed":
                    why = "missed_tower"
                elif x.get("outcome") == "off_tower":
                    why = "released_away"
        if env.cube_grasped(nxt):
            why = "holding_at_end"
        if why is None:
            why = "holding_at_end" if any(x["ev"] == "lift" and x["cube"] == nxt for x in after) else "never_lifted"
        out["failure"] = why
        out["failed_at_stage"] = stage
        out["empty_after_last_place"] = sum(x["ev"] == "empty" for x in after)
        out["tries_after_last_place"] = sum(x["ev"] == "grasp_try" for x in after)
        return out
