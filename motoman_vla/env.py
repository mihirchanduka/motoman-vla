from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import config as C


@dataclass
class TaskSpec:
    kind: str
    cube: int
    plate: int | None
    cube_colors: list[str] = field(default_factory=list)
    plate_colors: list[str] = field(default_factory=list)
    order: list[int] = field(default_factory=list)

    @property
    def instruction(self) -> str:
        if self.kind.startswith("stack"):
            c = [self.cube_colors[i] for i in self.order]
            s = f"stack the {c[1]} cube on the {c[0]} cube"
            return s if len(c) == 2 else s + f", then the {c[2]} cube on the {c[1]} cube"
        c = self.cube_colors[self.cube]
        if self.kind == "pick":
            return f"pick up the {c} cube"
        return f"put the {c} cube on the {self.plate_colors[self.plate]} plate"


class MotomanShelfEnv:
    def __init__(
        self,
        cameras: list[str] | None = None,
        image_hw: tuple[int, int] = C.IMAGE_HW,
        randomize_visuals: bool = True,
    ):
        self.m = mujoco.MjModel.from_xml_path(str(C.SCENE_XML))
        self.d = mujoco.MjData(self.m)
        self.cameras = list(C.POLICY_CAMERAS if cameras is None else cameras)
        self.image_hw = image_hw
        self.randomize_visuals = randomize_visuals
        self.n_substeps = int(round(1.0 / (C.FPS * self.m.opt.timestep)))
        self._renderer: mujoco.Renderer | None = None

        m = self.m
        self.arm_qadr = np.array([m.joint(C.MJ_PREFIX + j).qposadr[0] for j in C.ARM_JOINTS])
        self.arm_dadr = np.array([m.joint(C.MJ_PREFIX + j).dofadr[0] for j in C.ARM_JOINTS])
        self.arm_act = np.array([m.actuator(C.MJ_PREFIX + j.replace("_joint", "")).id for j in C.ARM_JOINTS])
        self.arm_lo = m.actuator_ctrlrange[self.arm_act, 0]
        self.arm_hi = m.actuator_ctrlrange[self.arm_act, 1]
        self.torso_qadr = m.joint(C.MJ_PREFIX + C.TORSO_JOINT).qposadr[0]
        self.torso_act = m.actuator(C.MJ_PREFIX + C.TORSO_JOINT.replace("_joint", "")).id
        self.grip_act = m.actuator(C.GRIPPER_ACTUATOR).id
        self.left_grip_act = m.actuator("1_2f85_fingers_actuator").id
        self.grip_qadr = np.array([m.joint(j).qposadr[0] for j in C.GRIPPER_DRIVER_JOINTS])
        self.cube_bodies = [m.body(f"cube_{i}").id for i in range(C.N_CUBES)]
        self.cube_geoms = [m.geom(f"cube_{i}_geom").id for i in range(C.N_CUBES)]
        self.cube_qadr = [m.joint(f"cube_{i}_joint").qposadr[0] for i in range(C.N_CUBES)]
        self.cube_dadr = [m.joint(f"cube_{i}_joint").dofadr[0] for i in range(C.N_CUBES)]
        self.plate_bodies = [m.body(f"plate_{i}").id for i in range(C.N_PLATES)]
        self.plate_geoms = [m.geom(f"plate_{i}_geom").id for i in range(C.N_PLATES)]
        self.pad_geoms = {
            m.geom(n).id
            for n in ["2_2f85_right_pad1", "2_2f85_right_pad2", "2_2f85_left_pad1", "2_2f85_left_pad2"]
        }
        self.cam_ids = {c: m.camera(c).id for c in ["right_cam", "left_cam", "overview", "wrist_cam"]}


        body_acts = np.r_[self.arm_act, self.torso_act]
        body_dofs = np.r_[self.arm_dadr, m.joint(C.MJ_PREFIX + C.TORSO_JOINT).dofadr[0]]
        m.actuator_forcerange[body_acts] *= 10.0
        m.dof_damping[body_dofs] = 20.0


        m.site_rgba[:, 3] = 0.0

        self._cam_pos0 = m.cam_pos.copy()
        self._light_pos0 = m.light_pos.copy()
        self._light_diffuse0 = m.light_diffuse.copy()

        self.rng = np.random.default_rng()
        self.task: TaskSpec | None = None
        self.target_q = np.zeros(7)
        self.target_grip = 0.0
        self.t = 0
        self.substep_callback = None


    @property
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, self.image_hw[0], self.image_hw[1])
        return self._renderer

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def arm_q(self) -> np.ndarray:
        return self.d.qpos[self.arm_qadr].copy()

    def gripper_pos(self) -> float:
        return float(np.clip(self.d.qpos[self.grip_qadr].mean() / C.GRIPPER_DRIVER_MAX, 0.0, 1.0))

    def state(self) -> np.ndarray:
        return np.concatenate([self.arm_q(), [self.gripper_pos()]]).astype(np.float32)

    def cube_pos(self, i: int) -> np.ndarray:
        return self.d.xpos[self.cube_bodies[i]].copy()

    def cube_yaw(self, i: int) -> float:
        R = self.d.xmat[self.cube_bodies[i]].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def plate_pos(self, i: int) -> np.ndarray:
        return self.d.xpos[self.plate_bodies[i]].copy()

    def ee_pos(self) -> np.ndarray:
        return self.d.site(C.EE_SITE).xpos.copy()

    def render(self, camera: str) -> np.ndarray:
        r = self.renderer
        r.update_scene(self.d, camera=camera)
        return r.render().copy()

    def obs(self) -> dict:
        return {"state": self.state(), "images": {c: self.render(c) for c in self.cameras}}


    def spawn_box(self, kind: str | None = None) -> tuple[tuple[float, float], tuple[float, float]]:
        kind = kind or (self.task.kind if self.task else "pick")
        return (C.STACK_SPAWN_X, C.STACK_SPAWN_Y) if kind.startswith("stack") else (C.SPAWN_X, C.SPAWN_Y)

    def _sample_layout(self, kind: str = "pick") -> list[np.ndarray]:
        stack = kind.startswith("stack")
        radii = [C.PLATE_RADIUS] * C.N_PLATES + [C.CUBE_HALF * 1.45] * C.N_CUBES
        (x0, x1), (y0, y1) = self.spawn_box(kind)
        pts: list[np.ndarray] = []
        for n, r in enumerate(radii):
            if stack and n < C.N_PLATES:
                pts.append(np.array([3.0 + n, 3.0]))
                continue
            for _ in range(1000):
                p = np.array([self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)])
                if all(np.linalg.norm(p - q) > r + rq + 0.02 for q, rq in zip(pts, radii)):
                    pts.append(p)
                    break
            else:
                raise RuntimeError("layout sampling failed")
        return pts

    def reset(
        self, seed: int | None = None, task_kind: str | None = None, target: tuple[int, int | None] | None = None
    ) -> tuple[dict, dict]:

        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)


        cube_colors = list(self.rng.choice(list(C.CUBE_COLORS), C.N_CUBES, replace=False))
        plate_colors = list(self.rng.choice(list(C.PLATE_COLORS), C.N_PLATES, replace=False))
        for g, c in zip(self.cube_geoms, cube_colors):
            m.geom_rgba[g, :3] = C.CUBE_COLORS[c]
            m.geom_rgba[g, 3] = 1.0
        for g, c in zip(self.plate_geoms, plate_colors):
            m.geom_rgba[g, :3] = C.PLATE_COLORS[c]
            m.geom_rgba[g, 3] = 1.0


        pts = self._sample_layout(task_kind or "pick")
        for i, b in enumerate(self.plate_bodies):
            m.body_pos[b] = [pts[i][0], pts[i][1], C.SHELF_FLOOR_Z + 0.004]
        for i in range(C.N_CUBES):
            p = pts[C.N_PLATES + i]
            yaw = self.rng.uniform(-0.45, 0.45)
            a = self.cube_qadr[i]
            d.qpos[a : a + 3] = [p[0], p[1], C.SHELF_FLOOR_Z + C.CUBE_HALF + 0.001]
            d.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


        m.cam_pos[:] = self._cam_pos0
        m.light_pos[:] = self._light_pos0
        m.light_diffuse[:] = self._light_diffuse0
        if self.randomize_visuals:
            for c in ["right_cam", "left_cam"]:
                m.cam_pos[self.cam_ids[c]] += self.rng.normal(0, 0.01, 3)
            m.light_pos[:] += self.rng.normal(0, 0.15, m.light_pos.shape)
            m.light_diffuse[:] *= self.rng.uniform(0.75, 1.25)


        q0 = C.HOME_Q + self.rng.uniform(-0.05, 0.05, 7)
        d.qpos[self.torso_qadr] = C.TORSO_POS
        d.ctrl[self.torso_act] = C.TORSO_POS
        d.qpos[self.arm_qadr] = q0
        d.ctrl[self.arm_act] = q0
        d.ctrl[self.grip_act] = 0.0
        d.ctrl[self.left_grip_act] = 0.0
        self.target_q = q0.copy()
        self.target_grip = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(100):
            mujoco.mj_step(m, d)

        kind = task_kind or str(self.rng.choice(["pick", "place"]))
        self.task = TaskSpec(
            kind=kind,
            cube=int(self.rng.integers(C.N_CUBES)),
            plate=int(self.rng.integers(C.N_PLATES)) if kind == "place" else None,
            cube_colors=cube_colors,
            plate_colors=plate_colors,
        )
        if kind.startswith("stack"):
            n = int(kind[-1])
            order = [int(i) for i in self.rng.permutation(C.N_CUBES)[:n]]
            if target is not None:
                order = [int(i) for i in target]
                assert len(order) == n
            self.task.order, self.task.cube = order, order[1]
            for i, b in enumerate(self.plate_bodies):
                m.body_pos[b] = [3.0 + i, 3.0, 0.0]
            mujoco.mj_forward(m, d)
        elif target is not None:
            self.task.cube = int(target[0])
            if kind == "place":
                self.task.plate = int(target[1]) if target[1] is not None else self.task.plate
        self.t = 0
        return self.obs(), {"instruction": self.task.instruction, "task": self.task}


    def step(self, action: np.ndarray, render: bool = True) -> tuple[dict | None, dict]:
        action = np.asarray(action, dtype=np.float64)
        q_cmd = np.clip(action[:7], self.arm_lo, self.arm_hi)

        dq = np.clip(q_cmd - self.target_q, -C.MAX_JOINT_STEP, C.MAX_JOINT_STEP)
        q_new = self.target_q + dq
        grip_new = float(np.clip(action[7], 0.0, 1.0))

        q_old = self.target_q
        for k in range(1, self.n_substeps + 1):
            a = k / self.n_substeps
            self.d.ctrl[self.arm_act] = (1 - a) * q_old + a * q_new
            self.d.ctrl[self.grip_act] = grip_new * C.GRIPPER_CTRL_MAX
            mujoco.mj_step(self.m, self.d)
            if self.substep_callback is not None:
                self.substep_callback(self)
        self.target_q = q_new
        self.target_grip = grip_new
        self.t += 1
        info = {"success": self.success()}
        return (self.obs() if render else None), info


    def cube_grasped(self, i: int) -> bool:
        g = self.cube_geoms[i]
        touching = set()
        for c in self.d.contact[: self.d.ncon]:
            if c.geom1 == g and c.geom2 in self.pad_geoms:
                touching.add(c.geom2)
            elif c.geom2 == g and c.geom1 in self.pad_geoms:
                touching.add(c.geom1)
        left = any(self.m.geom(x).name.startswith("2_2f85_left") for x in touching)
        right = any(self.m.geom(x).name.startswith("2_2f85_right") for x in touching)
        return left and right

    def cube_on(self, top: int, bottom: int) -> bool:
        p, q = self.cube_pos(top), self.cube_pos(bottom)
        return bool(np.linalg.norm(p[:2] - q[:2]) < 0.025 and 0.04 < p[2] - q[2] < 0.06)

    def cube_still(self, i: int) -> bool:
        a = self.cube_dadr[i]
        return bool(np.linalg.norm(self.d.qvel[a : a + 3]) < 0.05)

    def stack_stage(self) -> int:
        o = self.task.order
        k = 0
        while k + 1 < len(o) and self.cube_on(o[k + 1], o[k]):
            k += 1
        return k

    def success(self) -> bool:
        t = self.task
        if t is None:
            return False
        if t.kind.startswith("stack"):
            return bool(self.stack_stage() == len(t.order) - 1
                        and all(self.cube_still(i) and not self.cube_grasped(i) for i in t.order))
        p = self.cube_pos(t.cube)
        if t.kind == "pick":
            return bool(p[2] > C.SHELF_FLOOR_Z + C.CUBE_HALF + 0.04 and self.cube_grasped(t.cube))
        q = self.plate_pos(t.plate)
        on_plate = np.linalg.norm(p[:2] - q[:2]) < C.PLATE_RADIUS - 0.01 and p[2] < q[2] + 0.004 + C.CUBE_HALF + 0.015
        a = self.cube_dadr[t.cube]
        still = np.linalg.norm(self.d.qvel[a : a + 3]) < 0.05
        return bool(on_plate and still and not self.cube_grasped(t.cube))
