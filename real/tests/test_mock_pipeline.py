"""Component smoke tests for the mock pipeline (no VLM, no hardware)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from utils import get_config
from real.main_real import CONFIG_PATH
from real.ik import FlexivIKSolver
from real.mock_scene import MockScene
from real.robot.mock import MockRobot
from real.perception.camera import MockCamera
from real.perception.tracker import OracleTracker
from real.real_env import ReKepRealEnv
from real import frames


@pytest.fixture(scope='module')
def cfg():
    return get_config(config_path=CONFIG_PATH)


@pytest.fixture()
def env(cfg):
    env_config = cfg['env']
    ik = FlexivIKSolver(reset_joint_pos=env_config['robot']['reset_joint_pos'])
    scene = MockScene(cfg['mock_scene'], env_config['gripper'])
    robot = MockRobot(env_config['robot'], env_config['bounds_min'],
                      env_config['bounds_max'], ik, scene)
    camera = MockCamera(env_config['camera'][0], scene, env_config['table_z'])
    tracker = OracleTracker(scene)
    return ReKepRealEnv(env_config, robot, camera, tracker, ik)


def test_render_contract(env):
    obs = env.get_cam_obs()
    assert set(obs.keys()) == {0}
    o = obs[0]
    H, W = o['rgb'].shape[:2]
    assert o['rgb'].dtype == np.uint8 and o['rgb'].shape == (H, W, 3)
    assert o['depth'].shape == (H, W) and o['points'].shape == (H, W, 3)
    assert np.isfinite(o['points']).all(), 'every pixel must hit geometry'
    assert o['seg'].shape == (H, W)
    # Both mock objects visible.
    assert (o['seg'] == 2).sum() > 50, 'red eraser not visible'
    assert (o['seg'] == 3).sum() > 50, 'blue box not visible'
    # Non-object mask (table + background) must be large enough that the
    # upstream max_mask_ratio filter skips it.
    assert (o['seg'] == 1).mean() > 0.5
    # Table surface visible at the measured height in the central region.
    central = (np.abs(o['points'][..., 0] - 0.55) < 0.1) & (np.abs(o['points'][..., 1]) < 0.05)
    assert abs(np.median(o['points'][central][:, 2]) - env.table_z) < 0.005


def test_object_points_world_accuracy(env, cfg):
    obs = env.get_cam_obs()[0]
    for seg_id, obj_cfg in [(2, cfg['mock_scene']['objects'][0]),
                            (3, cfg['mock_scene']['objects'][1])]:
        pts = obs['points'][obs['seg'] == seg_id]
        center_xy = np.median(pts[:, :2], axis=0)
        top_z = np.max(pts[:, 2])
        expected_top = obj_cfg['center'][2] + obj_cfg['size'][2] / 2
        assert np.linalg.norm(center_xy - np.array(obj_cfg['center'][:2])) < 0.03
        assert abs(top_z - expected_top) < 0.01


def test_env_interface_contract(env):
    env.reset()
    ee = env.get_ee_pose()
    assert ee.shape == (7,)
    assert env.get_arm_joint_postions().shape == (7,)  # (sic)
    assert env.get_gripper_open_action() == -1.0
    assert env.get_gripper_close_action() == 1.0
    assert env.get_gripper_null_action() == 0.0
    assert not env.is_grasping()
    cp = env.get_collision_points()
    assert cp.shape[1] == 3 and len(cp) >= 300
    # Collision points must ride near the EE.
    assert np.linalg.norm(np.median(cp, axis=0) - ee[:3]) < 0.35


def test_sdf_sign_convention(env):
    env.get_cam_obs()
    sdf = env.get_sdf_voxels(0.01, exclude_robot=False, exclude_obj_in_hand=False)
    bounds_min, bounds_max = env.bounds_min, env.bounds_max
    shape = np.ceil((bounds_max - bounds_min) / 0.01).astype(int)
    assert sdf.shape == tuple(shape)
    # Voxel inside the blue box must be positive; far free space negative.
    def vox(p):
        return tuple(np.floor((np.array(p) - bounds_min) / 0.01).astype(int))
    assert sdf[vox([0.55, 0.14, 0.01])] > 0, 'inside blue box should be positive'
    assert sdf[vox([0.40, -0.30, 0.40])] < 0, 'free space should be negative'


def test_execute_action_and_grasp_cycle(env):
    env.reset()
    obs = env.get_cam_obs()
    env.register_keypoints([[0.55, -0.12, -0.001], [0.55, 0.14, 0.029]])
    kps = env.get_keypoint_positions()
    assert kps.shape == (2, 3)
    # Move above the eraser, approach axis straight down (EE x = -z world).
    down = frames.tool_pose_to_ee_pose(np.array([0.55, -0.12, 0.10, 0, 1, 0, 0]))
    steps0 = env.step_counter
    env.execute_action(np.concatenate([down, [0.0]]), precise=True)
    assert env.step_counter > steps0, 'step counter must advance'
    pos_err, _ = env.compute_target_delta_ee(down)
    assert pos_err < 0.03
    # Descend to the grasp height and close.
    grasp = down.copy()
    grasp[2] = -0.011
    env.execute_action(np.concatenate([grasp, [1.0]]), precise=True)
    assert env.is_grasping(), 'gripper should stall on the eraser -> held'
    assert env.is_grasping(env.get_object_by_keypoint(0))
    assert not env.is_grasping(env.get_object_by_keypoint(1))
    # Lift; the eraser keypoint must follow the EE upward.
    lift = grasp.copy()
    lift[2] = 0.15
    env.execute_action(np.concatenate([lift, [0.0]]), precise=True)
    kps2 = env.get_keypoint_positions()
    assert kps2[0][2] > 0.05, f'held eraser keypoint should rise, got z={kps2[0][2]:.3f}'
    # Release: object drops back to the table.
    env.open_gripper()
    assert not env.is_grasping()
    kps3 = env.get_keypoint_positions()
    assert kps3[0][2] < 0.05, 'released eraser should fall back near the table'


def test_invalid_gripper_action_raises(env):
    env.reset()
    ee = env.get_ee_pose()
    with pytest.raises(ValueError):
        env.execute_action(np.concatenate([ee, [0.5]]), precise=False)


def test_slip_releases_inhand_keypoints(env):
    """Regression (review finding): after a mid-transport slip, keypoints
    must stop riding the empty hand so the tracker can re-acquire."""
    env.reset()
    env.get_cam_obs()
    env.register_keypoints([[0.55, -0.12, -0.001], [0.55, 0.14, 0.029]])
    down = frames.tool_pose_to_ee_pose(np.array([0.55, -0.12, -0.011, 0, 1, 0, 0]))
    env.execute_action(np.concatenate([down, [1.0]]), precise=True)
    assert env.is_grasping()
    lift = down.copy()
    lift[2] = 0.20
    env.execute_action(np.concatenate([lift, [0.0]]), precise=True)
    assert env.get_keypoint_positions()[0][2] > 0.10
    # Force a slip: scene detaches the object and the jaws collapse to air.
    scene = env.robot.scene
    scene.on_gripper_open()
    env.robot._gripper_stall_width = None
    env.robot._gripper_target = 0.002
    for _ in range(20):
        env._tick()
    assert not env.is_grasping(), 'width collapse must clear held state'
    assert env._inhand_kp == {}, 'in-hand keypoints must be invalidated on slip'
    kps = env.get_keypoint_positions()
    assert kps[0][2] < 0.05, f'dropped keypoint must not ride the EE (z={kps[0][2]:.3f})'


def test_sdf_keeps_placement_target_while_holding(env):
    """Regression (review finding): the in-hand SDF exclusion must not erase
    the placement target (blue box) from the obstacle field."""
    env.reset()
    env.get_cam_obs()
    env.register_keypoints([[0.55, -0.12, -0.001], [0.55, 0.14, 0.029]])
    down = frames.tool_pose_to_ee_pose(np.array([0.55, -0.12, -0.011, 0, 1, 0, 0]))
    env.execute_action(np.concatenate([down, [1.0]]), precise=True)
    assert env.is_grasping()
    # Hover 5 cm above the box: the stage-3 descent replan configuration.
    above = frames.tool_pose_to_ee_pose(np.array([0.55, 0.14, 0.08, 0, 1, 0, 0]))
    env.execute_action(np.concatenate([above, [0.0]]), precise=True)
    env.get_cam_obs()
    sdf = env.get_sdf_voxels(0.01)  # default excludes: robot + in-hand
    vox = tuple(np.floor((np.array([0.55, 0.14, 0.015]) - env.bounds_min) / 0.01).astype(int))
    assert sdf[vox] > 0, 'placement-target box erased from SDF while holding'
