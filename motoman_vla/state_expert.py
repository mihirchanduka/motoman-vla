from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from . import config as C
from .env import MotomanShelfEnv
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from .ik import ArmIK, grasp_rotation

EMPTY = -1
HALF = C.CUBE_HALF
CORRIDOR_ANG = np.deg2rad(8.0)
CORRIDOR_POS = 0.012
RIGHT_SHOULDER_XY = np.array([0.27, 0.30])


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
        rots = Rot.from_matrix(np.stack([self.R0, self.R1]))
        return p, Slerp([0, 1], rots)([s]).as_matrix()[0]


def grasp_yaw(cube_xy: np.ndarray, cube_yaw: float) -> float:
    d = cube_xy - RIGHT_SHOULDER_XY
    natural = np.arctan2(d[0], d[1])
    candidates = [_wrap(-cube_yaw + k * np.pi / 2) for k in range(-2, 3)]
    candidates = [c for c in candidates if abs(c) <= np.deg2rad(45) + 1e-6]
    return min(candidates, key=lambda c: abs(_wrap(c - natural)))


def _angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.linalg.norm(Rot.from_matrix(Ra.T @ Rb).as_rotvec()))


def _face_yaw(Rcube: np.ndarray) -> float:
    k = int(np.argmax(np.abs(Rcube[2, :])))
    j = (k + 1) % 3
    return float(np.arctan2(Rcube[1, j], Rcube[0, j]))


def _level(R_grip: np.ndarray, R_rel: np.ndarray) -> np.ndarray:
    Rc = R_grip @ R_rel
    k = int(np.argmax(np.abs(Rc[2, :])))
    v = Rc[:, k] * np.sign(Rc[2, k])
    axis = np.cross(v, [0, 0, 1.0])
    s, c = np.linalg.norm(axis), float(np.clip(v[2], -1, 1))
    if s < 1e-9:
        return R_grip
    return Rot.from_rotvec(axis / s * np.arctan2(s, c)).as_matrix() @ R_grip


def _line_coord(p, a, b) -> tuple[float, float]:
    d = b - a
    t = float(np.dot(p - a, d) / max(np.dot(d, d), 1e-9))
    return t, float(np.linalg.norm(p - (a + t * d)))


def PITCH_OF(Rm: np.ndarray) -> float:
    return float(np.arcsin(np.clip(-Rm[2, 2], -1, 1)))


@dataclass
class Seg(Segment):
    phase: str = ""
    expect: int | None = None
    watch: tuple | None = None
    boundary: bool = False

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        s = float(np.clip(_minjerk(t / self.duration) if self.duration > 0 else 1.0, 0.0, 1.0))
        p = (1 - s) * self.p0 + s * self.p1
        if np.allclose(self.R0, self.R1):
            return p, self.R1
        return p, Slerp([0, 1], Rot.from_matrix(np.stack([self.R0, self.R1])))([s]).as_matrix()[0]


class Plan:
    def __init__(self, p, Rm):
        self.segs: list[Seg] = []
        self.p, self.R, self.g = p, Rm, 0.0

    @property
    def T(self) -> float:
        return sum(s.duration for s in self.segs)

    def to(self, p, Rm=None, dur=None, grip=None, v=0.25, lo=0.8, **kw) -> "Plan":
        Rm = self.R if Rm is None else Rm
        grip = self.g if grip is None else grip
        dur = max(lo, float(np.linalg.norm(p - self.p)) / v) if dur is None else dur
        self.segs.append(Seg(dur, self.p.copy(), p.copy(), self.R, Rm, grip, **kw))
        self.p, self.R, self.g = p.copy(), Rm, grip
        return self

    def hold(self, dur, grip=None, **kw) -> "Plan":
        return self.to(self.p, self.R, dur=dur, grip=grip, **kw)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, float, int]:
        for i, s in enumerate(self.segs):
            if t <= s.duration:
                p, Rm = s.pose(t)
                return p, Rm, s.grip, i
            t -= s.duration
        s = self.segs[-1]
        return s.p1, s.R1, s.grip, len(self.segs) - 1


class StackStateExpert:
    PITCHES = [(55, 42), (48, 36), (42, 30), (36, 25), (30, 22), (25, 20)]
    CLEAR = 0.025
    MIN_LIFT = 0.065
    CARRY_V = 0.2
    DEV_TOL = 0.03
    MOVE_TOL = 0.015
    MAX_PINCH_Z = C.SHELF_FLOOR_Z + 0.24

    def __init__(self, env: MotomanShelfEnv, rng: np.random.Generator | None = None, dwell=(0.3, 0.7)):
        self.env = env
        self.ik = ArmIK(env.m)


        jr = env.m.jnt_range[[env.m.joint(C.MJ_PREFIX + j).id for j in C.ARM_JOINTS]]
        self.ik.lo, self.ik.hi = jr[:, 0] + 1e-3, jr[:, 1] - 1e-3
        self.rng = np.random.default_rng() if rng is None else rng
        self.dwell = dwell
        m = env.m
        self._robot_bodies = {
            i for i in range(m.nbody)
            if m.body(i).name.startswith(tuple(f"motoman_arm_right_link_{k}" for k in range(4, 8)) + ("2_2f85", "wrist_"))
        }
        self._cube_bodies = set(env.cube_bodies)
        self._cd = mujoco.MjData(m)
        self.home = self.ik.fk(C.HOME_Q)
        self.reset()

    def reset(self):
        self.plan: Plan | None = None
        self.t = 0.0
        self.q_label: np.ndarray | None = None
        self.since_replan = 0
        self._miss_count = 0
        self.replans: list[tuple[int, str]] = []
        self.phase = ""


    def held(self) -> int | None:
        for i in range(C.N_CUBES):
            if self.env.cube_grasped(i):
                return i
        return None

    def _on_top(self, i: int, pos: dict, exclude=()) -> int | None:
        for j, pj in pos.items():
            if j != i and j not in exclude:
                d = pj - pos[i]
                if np.linalg.norm(d[:2]) < 0.035 and 0.03 < d[2] < 0.07:
                    return j
        return None

    def _free_spot(self, pos: dict, near_xy: np.ndarray, exclude=()) -> np.ndarray:
        best, best_d = None, np.inf
        (x0, x1), (y0, y1) = self.env.spawn_box()
        for x in np.linspace(x0, x1, 12):
            for y in np.linspace(y0, y1, 7):
                xy = np.array([x, y])
                if all(np.linalg.norm(xy - p[:2]) > 0.085 for j, p in pos.items() if j not in exclude):
                    d = np.linalg.norm(xy - near_xy)
                    if d < best_d:
                        best, best_d = xy, d
        if best is None:
            raise RuntimeError("no free spot to put a cube down")
        return np.array([best[0], best[1], C.SHELF_FLOOR_Z + HALF])


    def make_plan(self) -> Plan | None:
        env, order = self.env, self.env.task.order
        n = len(order)
        qv = env.arm_q()
        p0, R0 = self.ik.fk(qv)
        pl = Plan(p0, R0)
        pl.g = 1.0 if env.target_grip > 0.5 else 0.0
        pl.complete = True
        pos = {i: env.cube_pos(i) for i in range(C.N_CUBES)}
        cube_R = {i: env.d.xmat[env.cube_bodies[i]].reshape(3, 3).copy() for i in range(C.N_CUBES)}
        yaw = {i: _face_yaw(cube_R[i]) for i in range(C.N_CUBES)}
        held = self.held()
        rel = {}
        if held is not None:
            rel[held] = R0.T @ cube_R[held]
        done = env.stack_stage()
        closed = env.gripper_pos() > 0.15 or env.target_grip > 0.5

        def travel_z(exclude):
            tops = [p[2] + HALF for j, p in pos.items() if j not in exclude]
            return min(self.MAX_PINCH_Z, max(tops) + self.CLEAR + HALF + 0.004)

        def grasp_geom(i, pitch):
            Rg = grasp_rotation(pitch, grasp_yaw(pos[i][:2], yaw[i]))
            return pos[i] + [0, 0, 0.004], Rg

        def lift(i, grasp, Rg, carry):
            a = Rg[:, 2]
            a_h = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
            z = max(grasp[2] + self.MIN_LIFT, travel_z({i}))
            up = np.array([grasp[0], grasp[1], z]) - 0.01 * a_h
            Rc = grasp_rotation(carry, grasp_yaw(pos[i][:2], yaw[i]))
            pl.to(up, Rc, dur=max(1.0, (z - grasp[2]) / 0.12), grip=1.0, phase="lift", expect=i)

        def release(i, first):
            pl.hold(0.3, phase="settle", expect=i, boundary=first)
            pl.hold(0.6, grip=0.0, phase="release")
            back = pl.R[:, 2] * [1, 1, 0]
            pl.to(pl.p + [0, 0, 0.025] - 0.05 * back / max(np.linalg.norm(back), 1e-6), dur=0.9, phase="retreat")

        def place(i, center, watch, carry):
            hz = max(center[2] + 0.004 + self.CLEAR, travel_z({i}))
            hover = np.array([center[0], center[1], hz])
            down = center + [0, 0, 0.004 + 0.010]
            z = pl.R[:, 2]
            Rc = grasp_rotation(carry, float(np.arctan2(z[0], z[1])))


            Rl = _level(Rc, rel[i]) if (i in rel and level_mode) else Rc
            if (not pl.segs and _angle(R0, Rl) < CORRIDOR_ANG and np.linalg.norm(p0[:2] - center[:2]) < CORRIDOR_POS
                    and down[2] - 0.005 < p0[2] < hz + 0.015):

                pl.to(down, Rl, dur=max(0.4, (p0[2] - down[2]) / 0.1), grip=1.0, phase="lower", expect=i, watch=watch)
            else:
                pl.to(hover, Rc, lo=1.0, v=self.CARRY_V, grip=1.0, phase="carry", expect=i, watch=watch, boundary=True)
                pl.to(down, Rl, dur=max(1.2, (hz - down[2]) / 0.1), phase="lower", expect=i, watch=watch)
            release(i, False)

        def grasp(i, pitch, carry):
            g, Rg = grasp_geom(i, pitch)
            pre = g - 0.10 * Rg[:, 2] + [0, 0, 0.03]
            w = (i, pos[i].copy())
            seg_t, perp = _line_coord(p0, pre, g)
            if (not pl.segs and pl.g < 0.5 and _angle(R0, Rg) < CORRIDOR_ANG
                    and -0.15 < seg_t < 1.1 and perp < CORRIDOR_POS):

                if np.linalg.norm(p0 - g) > 0.006:
                    pl.to(g, Rg, dur=max(0.4, 1.0 * (1 - seg_t)), phase="descend", expect=EMPTY, watch=w)
            else:
                pl.to(pre, Rg, lo=1.2, grip=0.0, phase="approach", expect=EMPTY, watch=w, boundary=True)
                pl.to(g, dur=1.0, phase="descend", expect=EMPTY, watch=w)
            pl.hold(dwell, phase="dwell", expect=EMPTY, watch=w)
            pl.hold(0.7, grip=1.0, phase="close")
            lift(i, g, Rg, carry)
            rel[i] = Rg.T @ cube_R[i]

        level_mode = True

        def phase(build, escape=True, allowed=()) -> bool:
            nonlocal qv, level_mode
            n0, snap = len(pl.segs), (pl.p, pl.R, pl.g)


            variants = [(False, True, kp) for kp in enumerate(self.PITCHES)] + [(False, False, kp) for kp in enumerate(self.PITCHES)]
            if escape and n0 == 0:
                variants += [(True, lv, kp) for lv in (True, False) for kp in enumerate(self.PITCHES)]
            for via_home, level_mode, (k, (pg, pc)) in variants:
                if via_home:
                    pl.to(self.home[0], self.home[1], lo=1.2, phase="escape", boundary=True)
                build(np.deg2rad(pg), np.deg2rad(pc), k)
                ok, q_end = self._validate(pl.segs[n0:], qv, pos, set(allowed))
                if ok:
                    qv = q_end
                    return True
                del pl.segs[n0:]
                pl.p, pl.R, pl.g = snap
            pl.complete = False
            return False


        if closed and held is None:
            nxt = order[done + 1] if done < n - 1 else None
            if nxt is not None and env.gripper_pos() < 0.5 and env.target_grip > 0.5:
                g, Rg = grasp_geom(nxt, PITCH_OF(R0))
                if np.linalg.norm(p0 - g) < 0.015 and phase(lambda pg, pc, k: (
                        pl.hold(0.5, grip=1.0, phase="close", boundary=True), lift(nxt, g, R0, pc),
                        rel.__setitem__(nxt, R0.T @ cube_R[nxt])), escape=False,
                        allowed=(nxt,)):
                    held = nxt
            if held is None:
                a_h = R0[:, 2] * [1, 1, 0]
                a_h /= max(np.linalg.norm(a_h), 1e-6)
                backoffs = [-0.05 * a_h, -0.04 * a_h + [0, 0, 0.02], -0.04 * a_h - [0, 0, 0.015], np.zeros(3)]
                ok = phase(lambda pg, pc, k: (
                    pl.hold(0.6, grip=0.0, phase="reopen", boundary=True),
                    pl.to(p0 + backoffs[k % len(backoffs)], dur=0.8, phase="reopen")), escape=False, allowed=range(C.N_CUBES))
                if not ok:
                    return None


        for _ in range(8):
            if held is not None:
                if done >= 1 and held == order[done]:
                    ok = phase(lambda pg, pc, k: release(held, len(pl.segs) == 0), escape=False,
                               allowed=(held, order[done - 1]))
                elif done < n - 1 and held == order[done + 1] and self._on_top(order[done], pos, {held}) is None:
                    base = order[done]
                    center = pos[base] + [0, 0, 2 * HALF]
                    ok = phase(lambda pg, pc, k: place(held, center, (base, pos[base].copy()), pc), allowed=(held, base))
                    pos[held] = center
                    done += 1
                else:
                    spot = self._free_spot(pos, pl.p[:2], exclude={held})
                    ok = phase(lambda pg, pc, k: place(held, spot, None, pc), allowed=(held,))
                    pos[held] = spot
                held = None
            else:
                if done >= n - 1:
                    break
                base, nxt = order[done], order[done + 1]
                target = next((j for j in (self._on_top(nxt, pos), self._on_top(base, pos)) if j is not None), nxt)
                dwell = float(self.rng.uniform(*self.dwell))


                if target == nxt:
                    center, w, allowed = pos[base] + [0, 0, 2 * HALF], (base, pos[base].copy()), (target, base)
                else:
                    center, w, allowed = self._free_spot(pos, pos[target][:2], exclude={target}), None, (target,)
                ok = phase(lambda pg, pc, k: (grasp(target, pg, pc), place(target, center, w, pc)), allowed=allowed)
                pos[target] = center
                if target == nxt:
                    done += 1
            if not ok:
                return pl if pl.segs else None

        hp, hR = self.home
        phase(lambda pg, pc, k: (pl.to(hp, hR, lo=1.2, grip=0.0, phase="home", expect=EMPTY, boundary=True),
                              pl.hold(1.0, phase="idle", expect=EMPTY)))
        return pl if pl.segs else None

    def _validate(self, segs: list[Seg], q: np.ndarray, scene: dict | None = None,
                  allowed: set = frozenset()) -> tuple[bool, np.ndarray]:

        tmp = Plan(segs[0].p0, segs[0].R0)
        tmp.segs = segs
        n = max(1, int(round(tmp.T * C.FPS)))
        self._scene, self._allowed = scene, allowed
        escaping = self._collides(q)
        for k in range(n):
            p, Rm, _, _ = tmp.at(min((k + 1) / C.FPS, tmp.T))
            q, ok = self.ik.solve(p, Rm, q)
            if not ok:
                return False, q
            if k % 2 == 0 or k == n - 1:
                hit = self._collides(q)
                if hit and not escaping:
                    return False, q
                escaping = escaping and hit
        return True, q

    def _collides(self, q) -> bool:
        env, m, d = self.env, self.env.m, self._cd
        d.qpos[:] = env.d.qpos
        d.qpos[env.arm_qadr] = q
        for i, p in (getattr(self, "_scene", None) or {}).items():
            d.qpos[env.cube_qadr[i]: env.cube_qadr[i] + 3] = p
        mujoco.mj_forward(m, d)
        ok_bodies = {env.cube_bodies[i] for i in getattr(self, "_allowed", ())}
        for c in d.contact[: d.ncon]:
            if c.dist > 0.004:
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = b1 in self._robot_bodies, b2 in self._robot_bodies
            if r1 == r2 or (b1 if r2 else b2) in ok_bodies:
                continue
            return True
        return False


    def _replan_reason(self) -> str | None:
        if self.plan is None:
            return "start"
        t_next = self.t + 1.0 / C.FPS
        if t_next > self.plan.T + 1e-6:
            return None if self.plan.segs[-1].phase == "idle" and self.env.success() else "plan_end"
        _, _, _, i_now = self.plan.at(self.t)
        _, _, _, i_next = self.plan.at(t_next)
        if i_next != i_now and self.plan.segs[i_next].boundary:
            return "phase"
        seg = self.plan.segs[i_now]
        if self.since_replan >= 3:
            p_plan, _, _, _ = self.plan.at(self.t)
            if np.linalg.norm(self.ik.fk(self.env.arm_q())[0] - p_plan) > self.DEV_TOL:
                return "deviation"
        if seg.expect is not None:
            held = self.held()
            bad = (held is not None) if seg.expect == EMPTY else (held != seg.expect)
            self._miss_count = self._miss_count + 1 if bad else 0
            if self._miss_count >= 2:
                return "lost_grasp" if seg.expect != EMPTY else "unexpected_hold"
        if seg.watch is not None:
            i, p = seg.watch
            if np.linalg.norm(self.env.cube_pos(i) - p) > self.MOVE_TOL:
                return "cube_moved"
        return None

    def act(self) -> np.ndarray | None:
        why = self._replan_reason()
        if why is not None:
            self.plan = self.make_plan()
            if self.plan is None:
                return None
            self.replans.append((self.env.t, why))
            self.t, self.since_replan, self._miss_count = 0.0, 0, 0
            self.q_label = self.env.arm_q()
        self.t += 1.0 / C.FPS
        self.since_replan += 1
        p, Rm, g, i = self.plan.at(self.t)
        self.phase = self.plan.segs[i].phase
        q, ok = self.ik.solve(p, Rm, self.q_label)
        if not ok:
            return None
        self.q_label = q
        return np.concatenate([q, [g]])

    def label_chunk(self, horizon: int = 50) -> np.ndarray | None:
        state = (self.plan, self.t, self.q_label, copy.deepcopy(self.rng.bit_generator.state))
        try:
            pl = self.make_plan()
            if pl is None:
                return None
            q, out = self.env.arm_q(), []
            for k in range(horizon):
                p, Rm, g, _ = pl.at((k + 1) / C.FPS)
                q, ok = self.ik.solve(p, Rm, q)
                if not ok:
                    return None
                out.append(np.r_[q, g])
            return np.asarray(out, dtype=np.float32)
        finally:
            self.plan, self.t, self.q_label = state[0], state[1], state[2]
            self.rng.bit_generator.state = state[3]


def ou_noise(rng: np.random.Generator, n: int, dim: int, sigma: float, theta: float = 0.15) -> np.ndarray:
    s = sigma * np.sqrt(1 - (1 - theta) ** 2)
    x, out = rng.normal(0, sigma, dim), np.empty((n, dim))
    for k in range(n):
        x = (1 - theta) * x + s * rng.normal(0, 1, dim)
        out[k] = x
    return out
