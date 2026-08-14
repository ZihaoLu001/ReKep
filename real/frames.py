"""Frame and quaternion conventions for the Flexiv port.

Conventions used across this package:

- ReKep world frame  = the robot base frame (z-up, meters).  Therefore
  ``world2robot_homo`` is the identity.
- ReKep poses are ``[x, y, z, qx, qy, qz, qw]`` (quaternion xyzw, scipy
  convention), exactly as in the upstream codebase.
- Flexiv RDK poses are ``[x, y, z, qw, qx, qy, qz]`` (quaternion wxyz).
- The Flexiv TCP frame ("tool frame") is the GN01 grasp center with the
  flange orientation: tool approach axis = local +Z.
- The ReKep EE frame is the same origin rotated by Ry(-pi/2) so that the
  approach axis is local +X (upstream's grasp cost/advance assume EE +X).
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

# Tool frame -> ReKep EE frame: rotate about tool Y by -90 deg, so that
# EE +X == tool +Z (approach axis) and EE +Y == tool +Y.
_R_TOOL2EE = R.from_euler('y', -np.pi / 2)
QUAT_TOOL2EE_XYZW = _R_TOOL2EE.as_quat()  # xyzw


def quat_wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[1:4], q[0:1]])


def quat_xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[3:4], q[0:3]])


def flexiv_pose_to_pose7(flexiv_pose):
    """[x,y,z,qw,qx,qy,qz] (RDK) -> [x,y,z,qx,qy,qz,qw] (ReKep)."""
    p = np.asarray(flexiv_pose, dtype=np.float64)
    return np.concatenate([p[:3], quat_wxyz_to_xyzw(p[3:7])])


def pose7_to_flexiv_pose(pose7):
    """[x,y,z,qx,qy,qz,qw] (ReKep) -> [x,y,z,qw,qx,qy,qz] (RDK)."""
    p = np.asarray(pose7, dtype=np.float64)
    return np.concatenate([p[:3], quat_xyzw_to_wxyz(p[3:7])])


def tool_pose_to_ee_pose(tool_pose7):
    """Flexiv TCP pose (xyzw quat, tool Z = approach) -> ReKep EE pose (EE X = approach)."""
    p = np.asarray(tool_pose7, dtype=np.float64)
    rot = R.from_quat(p[3:7]) * _R_TOOL2EE
    return np.concatenate([p[:3], rot.as_quat()])


def ee_pose_to_tool_pose(ee_pose7):
    """ReKep EE pose -> Flexiv TCP pose (both xyzw quats)."""
    p = np.asarray(ee_pose7, dtype=np.float64)
    rot = R.from_quat(p[3:7]) * _R_TOOL2EE.inv()
    return np.concatenate([p[:3], rot.as_quat()])


def pose7_to_homo(pose7):
    p = np.asarray(pose7, dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = R.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def homo_to_pose7(T):
    T = np.asarray(T, dtype=np.float64)
    quat = R.from_matrix(T[:3, :3]).as_quat()
    return np.concatenate([T[:3, 3], quat])
