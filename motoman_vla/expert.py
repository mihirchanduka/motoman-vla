from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import config as C
from .env import MotomanShelfEnv
from .ik import ArmIK, grasp_rotation

PITCH = np.deg2rad(55.0)
CARRY_PITCH = np.deg2rad(42.0)
LIFT = 0.065
RIGHT_SHOULDER_XY = np.array([0.27, 0.30])
HOME_PINCH = np.array([0.08, 0.78, 1.42])
HOME_PITCH = np.deg2rad(40.0)


def _minjerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau**3 * (10 - 15 * tau + 6 * tau**2)


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Segment:
    duration: float
    p0: np.ndarray
    p1: np.ndarray
    R0: np.ndarray
    R1: np.ndarray
    grip: float

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        s = _minjerk(t / self.duration) if self.duration > 0 else 1.0
        p = (1 - s) * self.p0 + s * self.p1
        if np.allclose(self.R0, self.R1):
            return p, self.R1
        rots = R.from_matrix(np.stack([self.R0, self.R1]))
        return p, Slerp([0, 1], rots)([s]).as_matrix()[0]


def grasp_yaw(cube_xy: np.ndarray, cube_yaw: float) -> float:
    d = cube_xy - RIGHT_SHOULDER_XY
    natural = np.arctan2(d[0], d[1])
    candidates = [_wrap(-cube_yaw + k * np.pi / 2) for k in range(-2, 3)]
    candidates = [c for c in candidates if abs(c) <= np.deg2rad(45) + 1e-6]
    return min(candidates, key=lambda c: abs(_wrap(c - natural)))


class ScriptedExpert:
    def __init__(self, env: MotomanShelfEnv):
        self.env = env
        self.ik = ArmIK(env.m)
        self.segments: list[Segment] = []
        self.q_label = C.HOME_Q.copy()
        self.total = 0.0


    PITCH_CANDIDATES = [(55, 42), (48, 36), (42, 30), (36, 25)]

    def plan(self) -> bool:
        self.q_start = self.env.arm_q()
        for pg, pc in self.PITCH_CANDIDATES:
            self._build(np.deg2rad(pg), np.deg2rad(pc))
            if self._validate():
                self.q_label = self.q_start.copy()
                return True
        self.q_label = self.q_start.copy()
        return False

    def _collision_setup(self):
        m = self.env.m
        if hasattr(self, "_robot_bodies"):
            return
        self._robot_bodies = {
            i
            for i in range(m.nbody)
            if m.body(i).name.startswith(("motoman_arm_right_link_4", "motoman_arm_right_link_5",
                                          "motoman_arm_right_link_6", "motoman_arm_right_link_7",
                                          "2_2f85", "wrist_"))
        }
        self._cd = mujoco.MjData(m)

    def _in_collision(self, q: np.ndarray, ignore_geoms: set[int]) -> bool:
        env, m, d = self.env, self.env.m, self._cd
        d.qpos[:] = env.d.qpos
        d.qpos[env.arm_qadr] = q
        mujoco.mj_forward(m, d)
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in self._robot_bodies, b2 in self._robot_bodies
            if r1 == r2 or c.dist > 0.004:
                continue
            other = c.geom2 if r1 else c.geom1
            if other in ignore_geoms:
                continue
            return True
        return False

    def _validate(self) -> bool:
        self._collision_setup()
        target_geom = {self.env.cube_geoms[self.env.task.cube]}
        q = self.q_start.copy()
        t_pre = self.segments[0].duration + self.segments[1].duration
        for k in range(self.n_steps):
            t = (k + 1) / C.FPS
            p, Rm, _ = self.target_pose(t)
            q, ok = self.ik.solve(p, Rm, q)
            if not ok:
                return False
            if k % 2 == 0 and self._in_collision(q, target_geom if t > t_pre - 0.05 else set()):
                return False
        return True

    def _build(self, pitch: float, carry_pitch: float) -> None:
        env, task = self.env, self.env.task
        p_start, R_start = self.ik.fk(self.q_start)

        cube = env.cube_pos(task.cube)
        yaw = grasp_yaw(cube[:2], env.cube_yaw(task.cube))
        Rg = grasp_rotation(pitch, yaw)
        a = Rg[:, 2]
        a_h = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])

        grasp = cube + np.array([0, 0, 0.004])
        pre = grasp - 0.10 * a + np.array([0, 0, 0.03])
        lift = grasp + np.array([0, 0, LIFT]) - 0.03 * a_h
        Rc = grasp_rotation(carry_pitch, yaw)

        def dur(p, q, v=0.25, lo=1.0):
            return max(lo, np.linalg.norm(q - p) / v)

        segs = [
            Segment(0.3, p_start, p_start, R_start, R_start, 0.0),
            Segment(dur(p_start, pre, lo=1.4), p_start, pre, R_start, Rg, 0.0),
            Segment(1.0, pre, grasp, Rg, Rg, 0.0),
            Segment(0.8, grasp, grasp, Rg, Rg, 1.0),
            Segment(1.0, grasp, lift, Rg, Rc, 1.0),
        ]
        if task.kind == "pick":
            segs.append(Segment(1.0, lift, lift, Rc, Rc, 1.0))
        else:
            plate = env.plate_pos(task.plate)

            above = plate + np.array([0, 0, 0.004 + C.CUBE_HALF + LIFT])
            down = plate + np.array([0, 0, 0.004 + C.CUBE_HALF + 0.012])
            a_c = Rc[:, 2]
            retreat = down - 0.08 * a_c + np.array([0, 0, 0.03])
            segs += [
                Segment(dur(lift, above, lo=1.2), lift, above, Rc, Rc, 1.0),
                Segment(1.0, above, down, Rc, Rc, 1.0),
                Segment(0.6, down, down, Rc, Rc, 0.0),
                Segment(0.9, down, retreat, Rc, Rc, 0.0),
                Segment(0.5, retreat, retreat, Rc, Rc, 0.0),
            ]
        self.segments = segs
        self.total = sum(s.duration for s in segs)

    def target_pose(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        for s in self.segments:
            if t <= s.duration:
                p, Rm = s.pose(t)
                return p, Rm, s.grip
            t -= s.duration
        s = self.segments[-1]
        return s.p1, s.R1, s.grip

    @property
    def n_steps(self) -> int:
        return int(np.ceil(self.total * C.FPS))

    def action(self, step: int) -> np.ndarray | None:
        p, Rm, g = self.target_pose((step + 1) / C.FPS)
        q, ok = self.ik.solve(p, Rm, self.q_label)
        if not ok:
            return None
        self.q_label = q
        return np.concatenate([q, [g]])


def compute_home() -> np.ndarray:
    env = MotomanShelfEnv(cameras=[])
    ik = ArmIK(env.m)
    q, ok = ik.solve(HOME_PINCH, grasp_rotation(HOME_PITCH, 0.0), ik.rest_q, iters=1000)
    assert ok, "home IK failed"
    return q


def run_episode(
    env: MotomanShelfEnv,
    seed: int,
    task_kind: str | None = None,
    noise_std: float = 0.0,
    render: bool = True,
    target: tuple[int, int | None] | None = None,
) -> dict:

    obs, info = env.reset(seed=seed, task_kind=task_kind, target=target)
    expert = ScriptedExpert(env)
    if not expert.plan():
        return {"success": False, "frames": [], "instruction": info["instruction"], "reason": "plan"}
    rng = np.random.default_rng(seed + 7_919)
    frames = []
    success = False
    for k in range(expert.n_steps):
        act = expert.action(k)
        if act is None:
            return {"success": False, "frames": frames, "instruction": info["instruction"], "reason": "ik"}
        exec_act = act.copy()
        if noise_std > 0:
            exec_act[:7] += rng.normal(0, noise_std, 7)
        frames.append({"state": obs["state"], "images": obs["images"], "action": act.astype(np.float32)})
        obs, step_info = env.step(exec_act, render=render)
        if obs is None:
            obs = {"state": env.state(), "images": {}}
        success = step_info["success"]
    return {"success": success, "frames": frames, "instruction": info["instruction"], "task": info["task"]}
