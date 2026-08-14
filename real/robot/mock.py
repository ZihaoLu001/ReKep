"""Kinematic mock robot: tracks streamed tool-pose targets at capped speed,
maintains joint state via IK, and drives the MockScene's grasp attachment."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .base import RobotInterface
from .. import frames


class MockRobot(RobotInterface):

    def __init__(self, robot_config, bounds_min, bounds_max, ik, scene):
        self.ik = ik
        self.scene = scene
        self.control_hz = float(robot_config['control_hz'])
        self.max_linear_vel = float(robot_config['max_linear_vel'])
        self.max_angular_vel = float(robot_config['max_angular_vel'])
        self.ee_z_min = float(robot_config['ee_z_min'])
        # Mirror the hardware wrapper: clamp commanded targets to the motion
        # box (tighter than the planning bounds).
        self.bounds_min = np.asarray(robot_config.get('motion_bounds_min', bounds_min), dtype=np.float64)
        self.bounds_max = np.asarray(robot_config.get('motion_bounds_max', bounds_max), dtype=np.float64)
        self.q = np.array(robot_config['reset_joint_pos'], dtype=np.float64)
        self.tool_pose = ik.fk_tool(self.q)
        self._target = self.tool_pose.copy()
        self.gripper_width = 0.085
        self._gripper_target = self.gripper_width
        self._gripper_speed = 0.05
        self._gripper_stall_width = None

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_tool_pose(self):
        return self.tool_pose.copy()

    def get_joint_positions(self):
        return self.q.copy()

    def get_gripper_width(self):
        return float(self.gripper_width)

    def servo_tool_pose(self, pose7):
        pose7 = np.asarray(pose7, dtype=np.float64).copy()
        pose7[:3] = np.clip(pose7[:3], self.bounds_min, self.bounds_max)
        pose7[2] = max(pose7[2], self.ee_z_min)
        self._target = pose7

    def wait_tick(self, dt):
        # Translate toward the target at capped linear speed.
        delta = self._target[:3] - self.tool_pose[:3]
        dist = np.linalg.norm(delta)
        max_step = self.max_linear_vel * dt
        if dist > 1e-9:
            self.tool_pose[:3] += delta * min(1.0, max_step / dist)
        # Rotate toward the target at capped angular speed.
        r_cur = Rot.from_quat(self.tool_pose[3:7])
        r_tgt = Rot.from_quat(self._target[3:7])
        r_delta = r_tgt * r_cur.inv()
        ang = np.linalg.norm(r_delta.as_rotvec())
        max_ang = self.max_angular_vel * dt
        if ang > 1e-9:
            frac = min(1.0, max_ang / ang)
            r_new = Rot.from_rotvec(r_delta.as_rotvec() * frac) * r_cur
            self.tool_pose[3:7] = r_new.as_quat()
        # Gripper width dynamics with stall-on-object.
        w_delta = self._gripper_target - self.gripper_width
        w_step = self._gripper_speed * dt
        if abs(w_delta) > 1e-9:
            self.gripper_width += np.sign(w_delta) * min(abs(w_delta), w_step)
        if self._gripper_stall_width is not None:
            self.gripper_width = max(self.gripper_width, self._gripper_stall_width)
        # Update joints via IK (seeded at the previous solution).
        ee_pose = frames.tool_pose_to_ee_pose(self.tool_pose)
        res = self.ik.solve(frames.pose7_to_homo(ee_pose), max_iterations=30,
                            initial_joint_pos=self.q)
        if res.success:
            self.q = res.cspace_position
        # Carry the attached object along.
        self.scene.sync_attached(self.tool_pose)

    def move_gripper(self, width, speed, force):
        self._gripper_speed = float(speed)
        self._gripper_target = float(width)
        if width < self.gripper_width:  # closing
            stall = self.scene.on_gripper_close(self.tool_pose, float(width))
            self._gripper_stall_width = stall
        else:  # opening
            self._gripper_stall_width = None
            self.scene.on_gripper_open()
        # Blocking travel, like the hardware wrapper.
        travel = abs(self._gripper_target - self.gripper_width)
        for _ in range(int(np.ceil(travel / max(self._gripper_speed, 1e-4) * self.control_hz)) + 2):
            self.wait_tick(1.0 / self.control_hz)

    def stop(self):
        self._target = self.tool_pose.copy()
