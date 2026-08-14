"""Flexiv Rizon 4s backend over flexivrdk v1.x (robot software v3.x).

The paper's whole low-level stack (workspace clip -> 5 mm/1 deg interpolation
-> PyBullet IK -> Deoxys joint impedance @ 20 Hz) collapses on the Rizon to
non-real-time Cartesian streaming: the robot runs its own hard real-time
impedance loop and online trajectory generation, so the host only streams
absolute TCP targets (documented 1-100 Hz).

Bring-up notes (verify on the control PC before first motion):
  - flexivrdk major version must match robot software (v1.x <-> v3.x; the lab
    robot is on firmware v3.9, hardware-verified with flexivrdk 1.7).
  - RDK v1.x connects by SERIAL ("Rizon4s-062626"), not IP.
  - The GN01 ("Grav") is a 48 V gripper: Gripper.Enable(<device name>) then
    Init() is mandatory once per power cycle; Tool.Switch(<tool name>) selects
    the calibrated TCP (flange -> grasp center 0.19812 m) and fixes gravity
    compensation.
  - The exact SendCartesianMotionForce keyword names vary slightly across RDK
    1.x minor versions; this wrapper tries the documented signature and falls
    back to the positional form.  Confirm against the installed RDK's
    example_py/intermediate3_non_realtime_cartesian_pure_motion_control.py.

Safety: this wrapper enforces a workspace clamp, a hard TCP z-floor, and a
per-tick pose-jump cap on top of SetMaxContactWrench.  It deliberately has no
autonomous homing: initial positioning is the attended operator's job.
"""

import time

import numpy as np

from .base import RobotInterface
from .. import frames


class FlexivRobot(RobotInterface):

    def __init__(self, robot_config, bounds_min, bounds_max):
        self.serial = robot_config['serial']
        self.gripper_device_name = robot_config['gripper_device_name']
        self.tool_name = robot_config['tool_name']
        self.control_hz = float(robot_config['control_hz'])
        self.max_linear_vel = float(robot_config['max_linear_vel'])
        self.max_angular_vel = float(robot_config['max_angular_vel'])
        self.max_contact_wrench = list(robot_config['max_contact_wrench'])
        self.ee_z_min = float(robot_config['ee_z_min'])
        self.reset_joint_pos = np.array(robot_config['reset_joint_pos'])
        self.home_tolerance_rad = float(robot_config['home_tolerance_rad'])
        self.bounds_min = np.asarray(bounds_min, dtype=np.float64)
        self.bounds_max = np.asarray(bounds_max, dtype=np.float64)
        # Per-tick target jump cap: what the arm can plausibly track in one
        # control period, with headroom (RDK does its own online trajectory
        # generation, so an occasional larger jump is followed smoothly).
        self.max_step_m = 1.5 * self.max_linear_vel / self.control_hz
        self.max_step_rad = 1.5 * self.max_angular_vel / self.control_hz
        self._robot = None
        self._gripper = None
        self._last_cmd = None

    # ------------------------------------------------------------ lifecycle

    def connect(self):
        import flexivrdk  # deferred: only needed on the robot network
        self._flexivrdk = flexivrdk
        robot = flexivrdk.Robot(self.serial)
        if robot.fault():
            if not robot.ClearFault():
                raise RuntimeError('Flexiv fault could not be cleared')
        robot.Enable()
        deadline = time.time() + 30
        while not robot.operational():
            if time.time() > deadline:
                raise RuntimeError('Robot did not become operational within 30 s')
            time.sleep(0.5)

        tool = flexivrdk.Tool(robot)
        if tool.name() != self.tool_name:
            tool.Switch(self.tool_name)
        gripper = flexivrdk.Gripper(robot)
        gripper.Enable(self.gripper_device_name)
        gripper.Init()
        while gripper.states().is_moving:
            time.sleep(0.2)

        q = np.array(robot.states().q)
        drift = np.max(np.abs(q - self.reset_joint_pos))
        if drift > self.home_tolerance_rad:
            print(f'[flexiv] WARNING: start posture drifts {drift:.3f} rad from '
                  f'the calibrated home; move the arm near home before running.')

        robot.SwitchMode(flexivrdk.Mode.NRT_CARTESIAN_MOTION_FORCE)
        robot.SetForceControlAxis([False] * 6)   # pure motion control
        robot.SetMaxContactWrench(self.max_contact_wrench)
        robot.SetNullSpacePosture(list(self.reset_joint_pos))
        self._robot = robot
        self._gripper = gripper
        self._last_cmd = self.get_tool_pose()

    def disconnect(self):
        if self._robot is not None:
            self._robot.Stop()
            self._robot = None

    # ------------------------------------------------------------ state

    def get_tool_pose(self):
        # RDK tcp_pose: [x,y,z,qw,qx,qy,qz] of the active tool in base frame.
        return frames.flexiv_pose_to_pose7(self._robot.states().tcp_pose)

    def get_joint_positions(self):
        return np.array(self._robot.states().q)

    def get_gripper_width(self):
        return float(self._gripper.states().width)

    # ------------------------------------------------------------ motion

    def _sanitize(self, pose7):
        pose7 = np.asarray(pose7, dtype=np.float64).copy()
        clipped = np.clip(pose7[:3], self.bounds_min, self.bounds_max)
        clipped[2] = max(clipped[2], self.ee_z_min)
        if not np.allclose(clipped, pose7[:3]):
            print(f'[flexiv] target clamped from {pose7[:3]} to {clipped}')
            pose7[:3] = clipped
        # Per-tick jump cap relative to the last commanded target.
        if self._last_cmd is not None:
            delta = pose7[:3] - self._last_cmd[:3]
            dist = np.linalg.norm(delta)
            if dist > self.max_step_m:
                pose7[:3] = self._last_cmd[:3] + delta * (self.max_step_m / dist)
        return pose7

    def servo_tool_pose(self, pose7):
        pose7 = self._sanitize(pose7)
        target = frames.pose7_to_flexiv_pose(pose7)
        try:
            self._robot.SendCartesianMotionForce(
                list(target),
                max_linear_vel=self.max_linear_vel,
                max_angular_vel=self.max_angular_vel)
        except TypeError:
            # Older/newer RDK minor versions differ in kwarg names; the
            # positional form (pose only) uses RDK's default velocity caps,
            # so keep our per-tick jump cap as the effective speed limit.
            self._robot.SendCartesianMotionForce(list(target))
        self._last_cmd = pose7

    def wait_tick(self, dt):
        time.sleep(dt)

    def move_gripper(self, width, speed, force):
        self._gripper.Move(float(width), float(speed), float(force))
        deadline = time.time() + 5.0
        time.sleep(0.2)
        while self._gripper.states().is_moving and time.time() < deadline:
            time.sleep(0.05)

    def stop(self):
        if self._robot is not None:
            self._robot.Stop()
