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
    Init() is mandatory once per power cycle (THE JAWS PHYSICALLY CYCLE);
    Tool.Switch(<tool name>) selects the calibrated TCP (flange -> grasp
    center 0.19812 m) and fixes gravity compensation.
  - The exact SendCartesianMotionForce keyword names vary slightly across RDK
    1.x minor versions; this wrapper tries the documented signature and falls
    back to the positional form.  Confirm against the installed RDK's
    example_py/intermediate3_non_realtime_cartesian_pure_motion_control.py.
  - Align the robot-side (Flexiv Elements) safety zone with the
    `motion_bounds_*` box in real_config.yaml.

Safety layers in this wrapper, on top of SetMaxContactWrench and the physical
E-stop: a motion-bounds clamp on every commanded target, a hard TCP z-floor,
and a per-tick position AND rotation step cap anchored to the MEASURED pose
(so the commanded target never leads the real TCP by more than one tick of
travel -- this bounds the speed even if the RDK velocity-cap kwargs are
unavailable).  It deliberately has no autonomous homing: initial positioning
is the attended operator's job.
"""

import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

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
        # Commanded-target clamp box (tighter than the planning bounds).
        self.motion_min = np.asarray(robot_config.get('motion_bounds_min', bounds_min), dtype=np.float64)
        self.motion_max = np.asarray(robot_config.get('motion_bounds_max', bounds_max), dtype=np.float64)
        # Per-tick target lead over the MEASURED pose, with modest headroom.
        self.max_step_m = 1.5 * self.max_linear_vel / self.control_hz
        self.max_step_rad = 1.5 * self.max_angular_vel / self.control_hz
        self._robot = None
        self._gripper = None

    # ------------------------------------------------------------ lifecycle

    def connect(self):
        import flexivrdk  # deferred: only needed on the robot network
        self._flexivrdk = flexivrdk
        robot = flexivrdk.Robot(self.serial)
        if robot.fault():
            print('[flexiv] robot reports a fault; attempting ClearFault()')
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
        print('[flexiv] initializing GN01 gripper (jaws will cycle)...')
        gripper.Init()
        self._gripper = gripper
        self._wait_gripper_settled(timeout=15.0)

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
        """Clamp to the motion box and cap the target's lead over the
        MEASURED pose (position and rotation), so one tick of travel bounds
        the achievable speed regardless of RDK-side velocity settings."""
        pose7 = np.asarray(pose7, dtype=np.float64).copy()
        clipped = np.clip(pose7[:3], self.motion_min, self.motion_max)
        clipped[2] = max(clipped[2], self.ee_z_min)
        if not np.allclose(clipped, pose7[:3], atol=1e-6):
            print(f'[flexiv] target clamped from {np.round(pose7[:3], 4)} to {np.round(clipped, 4)}')
        pose7[:3] = clipped

        measured = self.get_tool_pose()
        delta = pose7[:3] - measured[:3]
        dist = np.linalg.norm(delta)
        if dist > self.max_step_m:
            pose7[:3] = measured[:3] + delta * (self.max_step_m / dist)
        r_cur = Rot.from_quat(measured[3:7])
        r_tgt = Rot.from_quat(pose7[3:7])
        rotvec = (r_tgt * r_cur.inv()).as_rotvec()
        ang = np.linalg.norm(rotvec)
        if ang > self.max_step_rad:
            r_capped = Rot.from_rotvec(rotvec * (self.max_step_rad / ang)) * r_cur
            pose7[3:7] = r_capped.as_quat()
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
            # Some RDK 1.x minors name the kwargs differently.  The positional
            # form uses RDK's default velocity caps, but _sanitize has already
            # bounded the target's lead over the measured pose to one tick of
            # travel, so the effective speed stays within our caps.
            self._robot.SendCartesianMotionForce(list(target))

    def wait_tick(self, dt):
        time.sleep(dt)

    # ------------------------------------------------------------ gripper

    def _wait_gripper_settled(self, timeout=6.0, stable_time=0.4):
        """Wait until the jaw width is stable (handles both completed moves
        and force-limited stalls on an object).  Robust to the is_moving
        latch race right after Move()/Init(): width stability is the ground
        truth, is_moving only shortens the wait."""
        deadline = time.time() + timeout
        last_w = self.get_gripper_width()
        stable_since = None
        while time.time() < deadline:
            time.sleep(0.05)
            w = self.get_gripper_width()
            if abs(w - last_w) < 2e-4:
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since > stable_time:
                    return
            else:
                stable_since = None
            last_w = w
        print('[flexiv] WARNING: gripper did not settle within timeout')

    def move_gripper(self, width, speed, force):
        self._gripper.Move(float(width), float(speed), float(force))
        self._wait_gripper_settled()

    def stop(self):
        if self._robot is not None:
            self._robot.Stop()
