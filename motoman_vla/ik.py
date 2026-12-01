from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from . import config as C


ARM_SITES = {"right": "2_2f85_pinch", "left": "1_2f85_pinch"}


def arm_joints(side: str) -> list[str]:
    return [j.replace("arm_right", f"arm_{side}") for j in C.ARM_JOINTS]


class ArmIK:
    def __init__(
        self,
        model: mujoco.MjModel,
        rest_q: np.ndarray | None = None,
        side: str = "right",
        torso_pos: float = C.TORSO_POS,
    ):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.torso_pos = torso_pos
        jids = [model.joint(C.MJ_PREFIX + j).id for j in arm_joints(side)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.lo = model.jnt_range[jids, 0] + 0.02
        self.hi = model.jnt_range[jids, 1] - 0.02
        self.site = model.site(ARM_SITES[side]).id
        self.torso_adr = model.jnt_qposadr[model.joint(C.MJ_PREFIX + C.TORSO_JOINT).id]
        self.rest_q = (C.REST_Q.copy() if side == "right" else np.zeros(7)) if rest_q is None else rest_q
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.torso_adr] = self.torso_pos
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        q0: np.ndarray,
        iters: int = 200,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
        nullspace_gain: float = 0.05,
    ) -> tuple[np.ndarray, bool]:
        q = np.array(q0, dtype=np.float64)
        self.d.qpos[self.torso_adr] = self.torso_pos
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            cur_p = self.d.site_xpos[self.site]
            cur_R = self.d.site_xmat[self.site].reshape(3, 3)
            e_p = pos - cur_p
            e_r = R.from_matrix(rot @ cur_R.T).as_rotvec()
            if np.linalg.norm(e_p) < pos_tol and np.linalg.norm(e_r) < rot_tol:
                return q, True
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp, self._jr])[:, self.dadr]
            e = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            N = np.eye(len(q)) - np.linalg.pinv(J) @ J
            dq += N @ (nullspace_gain * (self.rest_q - q))
            step = np.linalg.norm(dq)
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + 0.8 * dq, self.lo, self.hi)
        return q, False


def grasp_rotation(pitch: float, yaw: float) -> np.ndarray:
    z = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    y = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])
