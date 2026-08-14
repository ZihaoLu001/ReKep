"""Robot interface for the real/mock backends.

All poses at this layer are Flexiv TOOL poses: the GN01 grasp center with the
flange orientation (approach axis = local +Z), position in the robot base
frame, quaternion xyzw.  The conversion to/from the ReKep EE frame (approach
axis = local +X) happens once, inside ReKepRealEnv, via real.frames.
"""

import abc


class RobotInterface(abc.ABC):

    @abc.abstractmethod
    def connect(self):
        ...

    @abc.abstractmethod
    def disconnect(self):
        ...

    @abc.abstractmethod
    def get_tool_pose(self):
        """(7,) [x,y,z,qx,qy,qz,qw] grasp-center pose in base frame."""

    @abc.abstractmethod
    def get_joint_positions(self):
        """(7,) joint angles in rad."""

    @abc.abstractmethod
    def servo_tool_pose(self, pose7):
        """Stream an absolute tool-pose target (non-blocking); the backend
        performs its own online trajectory generation toward it."""

    @abc.abstractmethod
    def wait_tick(self, dt):
        """Advance one control period (sleep on hardware, step in mock)."""

    @abc.abstractmethod
    def move_gripper(self, width, speed, force):
        """Force-limited width command; blocks until the jaws stop moving."""

    @abc.abstractmethod
    def get_gripper_width(self):
        ...

    @abc.abstractmethod
    def stop(self):
        """Hold the current pose / stop streaming."""
