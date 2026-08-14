"""IK/FK for the Flexiv Rizon 4s, matching the upstream IKSolver contract.

Upstream (`ik_solver.py`) wraps NVIDIA Lula CCD IK from Isaac Sim.  The
solvers only rely on:

    result = ik_solver.solve(target_pose_homo, max_iterations=20,
                             initial_joint_pos=...)
    result.success            # bool
    result.num_descents       # int, <= max_iterations (reachability cost)
    result.position_error     # float (debug)
    result.cspace_position    # joint vector, len == len(reset_joint_pos)

This module provides the same contract with a damped-least-squares IK over a
kinematics-only MuJoCo model of the Rizon 4s (see configs/rizon4s_kinematics.xml).
Target poses are ReKep EE poses (approach axis = local +X) in the world frame;
``world2robot_homo`` is applied internally (identity in this port, where the
world frame is the robot base frame).
"""

import os
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

_XML_PATH = os.path.join(os.path.dirname(__file__), 'configs', 'rizon4s_kinematics.xml')

# Intersection of the lab nominal limits (flexiv_control safety.py) and the
# hardware envelope (menagerie model): joint 6's nominal lower (-1.74) lies
# outside the hardware range, so the hardware value binds there.
RIZON4S_Q_LOWER = np.array([-2.79, -2.27, -2.97, -1.87, -2.97, -1.4835, -2.97])
RIZON4S_Q_UPPER = np.array([2.79, 2.27, 2.97, 1.87, 2.97, 4.45, 2.97])


@dataclass
class IKResult:
    success: bool
    cspace_position: np.ndarray
    num_descents: int
    position_error: float
    rotation_error: float


class FlexivIKSolver:

    def __init__(self, reset_joint_pos, world2robot_homo=None,
                 q_lower=RIZON4S_Q_LOWER, q_upper=RIZON4S_Q_UPPER,
                 site='tcp_rekep'):
        self.model = mujoco.MjModel.from_xml_path(_XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site(site).id
        self.tool_site_id = self.model.site('tcp').id
        self.reset_joint_pos = np.asarray(reset_joint_pos, dtype=np.float64)
        assert self.reset_joint_pos.shape == (7,)
        self.world2robot_homo = np.eye(4) if world2robot_homo is None else np.asarray(world2robot_homo)
        self.q_lower = np.asarray(q_lower, dtype=np.float64)
        self.q_upper = np.asarray(q_upper, dtype=np.float64)

    # ------------------------------------------------------------------ FK

    def _site_pose(self, q, site_id):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[site_id].copy()
        rot = self.data.site_xmat[site_id].reshape(3, 3).copy()
        return pos, rot

    def fk(self, q):
        """ReKep EE pose7 [x,y,z,qx,qy,qz,qw] in robot base frame."""
        pos, rot = self._site_pose(np.asarray(q, dtype=np.float64), self.site_id)
        return np.concatenate([pos, R.from_matrix(rot).as_quat()])

    def fk_tool(self, q):
        """Flexiv TCP pose7 (flange-oriented grasp center), xyzw quat."""
        pos, rot = self._site_pose(np.asarray(q, dtype=np.float64), self.tool_site_id)
        return np.concatenate([pos, R.from_matrix(rot).as_quat()])

    def link_positions(self, q):
        """World positions of each link frame origin (for arm-exclusion capsules)."""
        self.data.qpos[:] = np.asarray(q, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self.data)
        names = ['link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7']
        pts = [self.data.body(n).xpos.copy() for n in names]
        pts.append(self.data.site_xpos[self.tool_site_id].copy())
        return np.array(pts)

    # ------------------------------------------------------------------ IK

    def solve(self, target_pose_homo, position_tolerance=0.01,
              orientation_tolerance=0.05, position_weight=1.0,
              orientation_weight=0.05, max_iterations=150,
              initial_joint_pos=None):
        target = self.world2robot_homo @ np.asarray(target_pose_homo, dtype=np.float64)
        target_pos = target[:3, 3]
        target_rot = target[:3, :3]

        q = np.array(self.reset_joint_pos if initial_joint_pos is None
                     else initial_joint_pos, dtype=np.float64)
        q = np.clip(q, self.q_lower, self.q_upper)

        max_iterations = max(int(max_iterations), 1)
        damping = 1e-3
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        pos_err_norm = np.inf
        rot_err_norm = np.inf
        for it in range(1, max_iterations + 1):
            self.data.qpos[:] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            cur_pos = self.data.site_xpos[self.site_id]
            cur_rot = self.data.site_xmat[self.site_id].reshape(3, 3)

            pos_err = target_pos - cur_pos
            rot_err = R.from_matrix(target_rot @ cur_rot.T).as_rotvec()
            pos_err_norm = float(np.linalg.norm(pos_err))
            rot_err_norm = float(np.linalg.norm(rot_err))
            if pos_err_norm < position_tolerance and rot_err_norm < orientation_tolerance:
                return IKResult(True, q, it, pos_err_norm, rot_err_norm)

            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            J = np.vstack([position_weight * jacp,
                           orientation_weight * jacr])
            err = np.concatenate([position_weight * pos_err,
                                  orientation_weight * rot_err])
            # Damped least squares step.
            JJt = J @ J.T
            dq = J.T @ np.linalg.solve(JJt + damping * np.eye(6), err)
            step = float(np.max(np.abs(dq)))
            if step > 0.5:
                dq *= 0.5 / step
            q = np.clip(q + dq, self.q_lower, self.q_upper)

        return IKResult(False, q, max_iterations, pos_err_norm, rot_err_norm)
