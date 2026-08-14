"""Foundation tests: frame conventions and Rizon 4s FK/IK.

The FK anchor is the lab's calibrated home posture
(ActAhead src/actahead/configs/calibration/lab_home_posture.json):
    q_rad  = [-0.060643, -0.399306, 0.0664, 1.68551, -0.023446, 0.496654, 0.022192]
    tcp    = [0.617278, -0.114555, 0.21163]  (base frame, GN01 grasp center)
    quat   = wxyz [-0.008243, 0.005045, 0.99995, 0.002545]  (tool straight down)
"""

import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from real import frames
from real.ik import FlexivIKSolver

LAB_HOME_Q = np.array([-0.060643, -0.399306, 0.0664, 1.68551, -0.023446, 0.496654, 0.022192])
LAB_HOME_TCP_POS = np.array([0.617278, -0.114555, 0.21163])
LAB_HOME_TCP_QUAT_WXYZ = np.array([-0.008243, 0.005045, 0.99995, 0.002545])


@pytest.fixture(scope='module')
def ik():
    return FlexivIKSolver(reset_joint_pos=LAB_HOME_Q)


def test_quat_roundtrip():
    q_xyzw = R.from_euler('xyz', [0.3, -0.2, 0.9]).as_quat()
    q_wxyz = frames.quat_xyzw_to_wxyz(q_xyzw)
    assert np.allclose(frames.quat_wxyz_to_xyzw(q_wxyz), q_xyzw)


def test_tool_to_ee_maps_approach_axis():
    # For any tool pose, the EE frame's +X must equal the tool frame's +Z.
    rng = np.random.default_rng(0)
    for _ in range(20):
        quat = R.random(random_state=rng).as_quat()
        tool_pose = np.concatenate([[0.5, 0.0, 0.3], quat])
        ee_pose = frames.tool_pose_to_ee_pose(tool_pose)
        tool_z = R.from_quat(quat).as_matrix()[:, 2]
        ee_x = R.from_quat(ee_pose[3:7]).as_matrix()[:, 0]
        assert np.allclose(ee_x, tool_z, atol=1e-9)
        # Round trip.
        back = frames.ee_pose_to_tool_pose(ee_pose)
        assert np.allclose(back[:3], tool_pose[:3])
        assert min(np.linalg.norm(back[3:7] - quat), np.linalg.norm(back[3:7] + quat)) < 1e-9


def test_fk_matches_lab_home_tcp(ik):
    tool_pose = ik.fk_tool(LAB_HOME_Q)
    pos_err = np.linalg.norm(tool_pose[:3] - LAB_HOME_TCP_POS)
    assert pos_err < 0.005, f'FK vs lab-calibrated home TCP: {pos_err*1000:.1f} mm'
    q_lab_xyzw = frames.quat_wxyz_to_xyzw(LAB_HOME_TCP_QUAT_WXYZ)
    ang = 2 * np.arccos(min(1.0, abs(float(np.dot(tool_pose[3:7], q_lab_xyzw)))))
    assert ang < np.deg2rad(1.0), f'FK orientation vs lab home: {np.rad2deg(ang):.2f} deg'


def test_rekep_ee_site_consistent_with_frames(ik):
    # fk() (tcp_rekep site) must equal frames.tool_pose_to_ee_pose(fk_tool()).
    rng = np.random.default_rng(1)
    for _ in range(10):
        q = rng.uniform(ik.q_lower * 0.5, ik.q_upper * 0.5)
        ee_a = ik.fk(q)
        ee_b = frames.tool_pose_to_ee_pose(ik.fk_tool(q))
        assert np.allclose(ee_a[:3], ee_b[:3], atol=1e-9)
        assert min(np.linalg.norm(ee_a[3:7] - ee_b[3:7]),
                   np.linalg.norm(ee_a[3:7] + ee_b[3:7])) < 1e-9


def test_ee_approach_axis_points_down_at_home(ik):
    # At the lab home the tool points straight down, so the ReKep EE +X axis
    # must be ~[0, 0, -1] -- this is what the top-down grasp cost rewards.
    ee = ik.fk(LAB_HOME_Q)
    ee_x = R.from_quat(ee[3:7]).as_matrix()[:, 0]
    assert np.dot(ee_x, [0, 0, -1]) > 0.999


def test_ik_roundtrip_from_perturbed_seed(ik):
    rng = np.random.default_rng(2)
    n_ok, iters = 0, []
    for _ in range(30):
        dq = rng.uniform(-0.4, 0.4, 7)
        q_target = np.clip(LAB_HOME_Q + dq, ik.q_lower, ik.q_upper)
        pose = ik.fk(q_target)
        T = frames.pose7_to_homo(pose)
        seed = np.clip(q_target + rng.uniform(-0.2, 0.2, 7), ik.q_lower, ik.q_upper)
        res = ik.solve(T, max_iterations=20, initial_joint_pos=seed)
        if res.success:
            n_ok += 1
            iters.append(res.num_descents)
            achieved = ik.fk(res.cspace_position)
            assert np.linalg.norm(achieved[:3] - pose[:3]) < 0.011
    assert n_ok >= 27, f'IK success {n_ok}/30'
    assert np.median(iters) <= 15, f'median iterations {np.median(iters)}'


def test_ik_none_seed_and_unreachable(ik):
    # None seed must not raise; unreachable target must fail gracefully.
    pose = ik.fk(LAB_HOME_Q)
    res = ik.solve(frames.pose7_to_homo(pose), max_iterations=20, initial_joint_pos=None)
    assert res.success
    far = np.eye(4)
    far[:3, 3] = [3.0, 0.0, 0.5]
    res = ik.solve(far, max_iterations=20, initial_joint_pos=None)
    assert not res.success
    assert res.num_descents == 20
    assert res.cspace_position.shape == (7,)
