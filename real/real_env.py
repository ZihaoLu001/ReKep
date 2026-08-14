"""ReKepRealEnv: the real-robot replacement for upstream ReKepOGEnv.

Implements exactly the interface main.py / the solvers / the visualizer
consume (world frame = robot base, meters, quaternions xyzw, EE approach
axis = EE local +X, gripper action encoding -1 open / 0 null / +1 close,
SDF positive inside obstacles, `get_arm_joint_postions` spelling kept).
"""

import datetime
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import transform_utils as T  # upstream, unmodified  # noqa: E402
from utils import angle_between_quats  # upstream, unmodified  # noqa: E402

from . import frames  # noqa: E402
from .perception.sdf import compute_sdf_voxels, arm_exclusion_spheres  # noqa: E402


def _sample_box(lo, hi, n, rng):
    return rng.uniform(lo, hi, size=(n, 3))


def build_gn01_collision_points(n_total=400, seed=0):
    """Point sample of the GN01 gripper + wrist in the ReKep EE frame
    (origin = grasp center, +X = approach axis, so the hardware sits at
    negative X).  Dimensions approximate the GN01 envelope."""
    rng = np.random.default_rng(seed)
    n = n_total // 4
    body = _sample_box([-0.20, -0.055, -0.045], [-0.06, 0.055, 0.045], n, rng)
    wrist = _sample_box([-0.27, -0.05, -0.05], [-0.20, 0.05, 0.05], n, rng)
    finger_l = _sample_box([-0.06, 0.035, -0.02], [0.005, 0.055, 0.02], n, rng)
    finger_r = _sample_box([-0.06, -0.055, -0.02], [0.005, -0.035, 0.02], n, rng)
    return np.concatenate([body, wrist, finger_l, finger_r], axis=0)


class ReKepRealEnv:

    def __init__(self, env_config, robot, camera, tracker, ik, verbose=False):
        self.config = env_config
        self.verbose = verbose
        self.robot = robot
        self.camera = camera
        self.tracker = tracker
        self.ik = ik
        self.bounds_min = np.array(env_config['bounds_min'])
        self.bounds_max = np.array(env_config['bounds_max'])
        self.interpolate_pos_step_size = env_config['interpolate_pos_step_size']
        self.interpolate_rot_step_size = env_config['interpolate_rot_step_size']
        self.table_z = float(env_config['table_z'])
        self.control_dt = 1.0 / float(env_config['robot']['control_hz'])
        self.reset_joint_pos = np.array(env_config['robot']['reset_joint_pos'])
        self.world2robot_homo = np.eye(4)  # world frame IS the base frame
        self.gripper_cfg = env_config['gripper']
        self.step_counter = 0
        self.disturbance_seq = None  # sim-only feature; accepted but unused
        self.video_cache = []
        self._video_stamps = []
        self.video_cache_size = env_config['video_cache_size']
        self.last_cam_obs = None
        self._gripper_open_cmd = True
        self._held = False
        self._grasped_object_id = None
        self._inhand_kp = {}       # keypoint idx -> position in EE frame (homogeneous)
        self._held_points_ee = None
        self._gripper_points_ee = build_gn01_collision_points()
        self._keypoint_objects = []

    # ------------------------------------------------------------ lifecycle

    def reset(self):
        self.robot.connect()
        q = self.robot.get_joint_positions()
        drift = np.max(np.abs(q - self.reset_joint_pos))
        if drift > self.config['robot'].get('home_tolerance_rad', 0.09):
            print(f'[env] WARNING: start posture {drift:.3f} rad from calibrated home.')
        self.open_gripper()
        self.video_cache = []
        self._video_stamps = []
        self.step_counter = 0

    # ------------------------------------------------------------ observations

    def get_cam_obs(self):
        obs = self.camera.get_obs()
        # Relabel pixels on the robot arm/gripper to the non-object id (1):
        # the fixed camera sees the arm over the table, and without this the
        # mask proposer treats gripper points as a scene object.
        arm_pts = self.ik.link_positions(self.get_arm_joint_postions())
        pts = obs['points']
        on_arm = np.zeros(pts.shape[:2], dtype=bool)
        for a, b in zip(arm_pts[:-1], arm_pts[1:]):
            ab = b - a
            denom = float(ab @ ab) + 1e-12
            t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
            closest = a + t[..., None] * ab
            on_arm |= np.linalg.norm(pts - closest, axis=-1) < 0.07
        obs['seg'] = np.where(on_arm, 1, obs['seg'])
        self.last_cam_obs = {0: obs}
        return self.last_cam_obs

    def _fresh_obs(self):
        return self.get_cam_obs()[0]

    # ------------------------------------------------------------ keypoints

    def register_keypoints(self, keypoints):
        keypoints = np.asarray(keypoints, dtype=np.float64).copy()
        obs = self.last_cam_obs[0] if self.last_cam_obs is not None else self._fresh_obs()
        # Snap each keypoint to the nearest currently observed surface point
        # (upstream registration snaps to object meshes; this keeps cached
        # programs honest when the scene shifted slightly since recording).
        pts = obs['points'].reshape(-1, 3)
        valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > self.table_z - 0.05)
        vpts = pts[valid]
        for i, kp in enumerate(keypoints):
            d = np.linalg.norm(vpts - kp, axis=1)
            j = int(np.argmin(d))
            if d[j] < 0.03 and d[j] > 1e-6:
                keypoints[i] = vpts[j]
        self.tracker.register(keypoints, obs['rgb'], obs['points'], obs['seg'])
        self._keypoint_objects = [self.tracker.keypoint_object(i)
                                  for i in range(len(keypoints))]
        self._num_keypoints = len(keypoints)

    def get_keypoint_positions(self):
        obs = self._fresh_obs()
        inhand = set(self._inhand_kp.keys()) if self._held else set()
        positions = self.tracker.track(obs['rgb'], obs['points'], skip_indices=inhand)
        if inhand:
            T_ee = frames.pose7_to_homo(self.get_ee_pose())
            for idx, p_local in self._inhand_kp.items():
                p = (T_ee @ p_local)[:3]
                positions[idx] = p
                self.tracker.override_position(idx, p)
        return positions

    def get_object_by_keypoint(self, keypoint_idx):
        return self._keypoint_objects[keypoint_idx]

    # ------------------------------------------------------------ grasp state

    def is_grasping(self, candidate_obj=None):
        if not self._held:
            return False
        if candidate_obj is None:
            return True
        return candidate_obj == self._grasped_object_id

    def _refresh_held(self):
        width = self.robot.get_gripper_width()
        held_threshold = self.gripper_cfg['air_close_width'] + self.gripper_cfg['min_held_width']
        was_held = self._held
        self._held = (not self._gripper_open_cmd) and width > held_threshold
        if was_held and not self._held:
            # Object slipped out with the jaws still commanded closed: stop
            # rigid propagation so the tracker re-acquires the dropped object.
            print('[env] grasp lost (jaw width collapsed); releasing in-hand keypoints')
            self._grasped_object_id = None
            self._inhand_kp = {}
            self._held_points_ee = None

    # ------------------------------------------------------------ robot state

    def get_ee_pose(self):
        return frames.tool_pose_to_ee_pose(self.robot.get_tool_pose())

    def get_ee_pos(self):
        return self.get_ee_pose()[:3]

    def get_ee_quat(self):
        return self.get_ee_pose()[3:]

    def get_arm_joint_postions(self):  # (sic) upstream spelling
        return self.robot.get_joint_positions()

    # ------------------------------------------------------------ collision / sdf

    def get_sdf_voxels(self, resolution, exclude_robot=True, exclude_obj_in_hand=True):
        obs = self.last_cam_obs[0] if self.last_cam_obs is not None else self._fresh_obs()
        exclude_spheres = []
        if exclude_robot:
            link_pts = self.ik.link_positions(self.get_arm_joint_postions())
            # Arm links get generous capsules; the wrist->TCP segment a tight
            # one, so real obstacles adjacent to the hand (e.g. the placement
            # target) survive in the obstacle field.
            exclude_spheres = arm_exclusion_spheres(link_pts[:-1], radius=0.09)
            exclude_spheres += arm_exclusion_spheres(link_pts[-2:], radius=0.055)
        if exclude_obj_in_hand and self._held and self._held_points_ee is not None:
            # Exclude the held object by its own frozen point cloud (identity,
            # like upstream) instead of a large region around the EE.
            T_ee = frames.pose7_to_homo(self.get_ee_pose())
            held_world = self._held_points_ee @ T_ee[:3, :3].T + T_ee[:3, 3]
            exclude_spheres += [(p, 0.025) for p in held_world[::4]]
        return compute_sdf_voxels(obs['points'], self.bounds_min, self.bounds_max,
                                  resolution, self.table_z,
                                  exclude_spheres=exclude_spheres)

    def get_collision_points(self, noise=True):
        T_ee = frames.pose7_to_homo(self.get_ee_pose())
        pts = self._gripper_points_ee
        if self._held and self._held_points_ee is not None:
            pts = np.concatenate([pts, self._held_points_ee], axis=0)
        return pts @ T_ee[:3, :3].T + T_ee[:3, 3]

    # ------------------------------------------------------------ execution

    def _tick(self):
        self.robot.wait_tick(self.control_dt)
        self.step_counter += 1
        self._refresh_held()
        frame = self.camera.get_rgb()
        if frame is not None:
            if frame.shape[1] > 640:  # downscale to bound video-cache RAM
                import cv2
                scale = 640 / frame.shape[1]
                frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)))
            self.video_cache.append(frame)
            self._video_stamps.append(time.time())
            if len(self.video_cache) > self.video_cache_size:
                self.video_cache.pop(0)
                self._video_stamps.pop(0)

    def _check_reached_ee(self, target_pos, target_xyzw, pos_threshold, rot_threshold):
        ee = self.get_ee_pose()
        pos_error = np.linalg.norm(ee[:3] - np.asarray(target_pos))
        rot_error = angle_between_quats(ee[3:7], np.asarray(target_xyzw))
        reached = pos_error < pos_threshold and rot_error < np.deg2rad(rot_threshold)
        return reached, pos_error, rot_error

    def _move_to_waypoint(self, target_pose_world, pos_threshold=0.02,
                          rot_threshold=3.0, max_steps=10):
        tool_target = frames.ee_pose_to_tool_pose(target_pose_world)
        count = 0
        while count < max_steps:
            reached, pos_error, rot_error = self._check_reached_ee(
                target_pose_world[:3], target_pose_world[3:7], pos_threshold, rot_threshold)
            if reached:
                break
            self.robot.servo_tool_pose(tool_target)
            self._tick()
            count += 1
        if count == max_steps:
            print(f'[env] pose not reached after {max_steps} steps '
                  f'(pos_error: {pos_error:.4f}, rot_error: {np.rad2deg(rot_error):.2f} deg)')

    def execute_action(self, action, precise=True):
        if precise:
            pos_threshold, rot_threshold = 0.03, 3.0
        else:
            pos_threshold, rot_threshold = 0.10, 5.0
        action = np.array(action).copy()
        assert action.shape == (8,)
        target_pose = action[:7]
        gripper_action = action[7]

        if np.any(target_pose[:3] < self.bounds_min) or np.any(target_pose[:3] > self.bounds_max):
            print('[env] target position out of bounds, clipping to workspace bounds')
            target_pose[:3] = np.clip(target_pose[:3], self.bounds_min, self.bounds_max)

        current_pose = self.get_ee_pose()
        pos_diff = np.linalg.norm(current_pose[:3] - target_pose[:3])
        rot_diff = angle_between_quats(current_pose[3:7], target_pose[3:7])
        if pos_diff < self.interpolate_pos_step_size and rot_diff < self.interpolate_rot_step_size:
            pose_seq = np.array([target_pose])
        else:
            from utils import get_linear_interpolation_steps, linear_interpolate_poses
            num_steps = get_linear_interpolation_steps(
                current_pose, target_pose,
                self.interpolate_pos_step_size, self.interpolate_rot_step_size)
            pose_seq = linear_interpolate_poses(current_pose, target_pose, num_steps)

        for pose in pose_seq[:-1]:
            self._move_to_waypoint(pose, 0.10, 5.0)
        self._move_to_waypoint(pose_seq[-1], pos_threshold, rot_threshold,
                               max_steps=20 if not precise else 40)
        pos_error, rot_error = self.compute_target_delta_ee(target_pose)

        if gripper_action == self.get_gripper_open_action():
            self.open_gripper()
        elif gripper_action == self.get_gripper_close_action():
            self.close_gripper()
        elif gripper_action == self.get_gripper_null_action():
            pass
        else:
            raise ValueError(f'Invalid gripper action: {gripper_action}')

        return pos_error, rot_error

    # ------------------------------------------------------------ gripper

    def close_gripper(self):
        if not self._gripper_open_cmd:
            return
        self.robot.move_gripper(self.gripper_cfg['close_width'],
                                self.gripper_cfg['speed'], self.gripper_cfg['force'])
        self._gripper_open_cmd = False
        self._refresh_held()
        if self._held:
            self._on_grasp()

    def open_gripper(self):
        if not self._gripper_open_cmd or self.robot.get_gripper_width() < self.gripper_cfg['open_width'] - 0.005:
            self.robot.move_gripper(self.gripper_cfg['open_width'],
                                    self.gripper_cfg['speed'], self.gripper_cfg['force'])
        self._gripper_open_cmd = True
        self._held = False
        self._grasped_object_id = None
        self._inhand_kp = {}
        self._held_points_ee = None

    def _on_grasp(self):
        """Identify the grasped object and freeze its keypoints + observed
        points into the EE frame (rigidity assumption while in hand).
        Uses a FRESH observation: the cached one predates the approach."""
        obs = self._fresh_obs()
        grasp_center = self.get_ee_pos()
        positions = self.tracker.track(obs['rgb'], obs['points'])
        T_ee_inv = np.linalg.inv(frames.pose7_to_homo(self.get_ee_pose()))
        # Bind to the object of the NEAREST keypoint: grasp stages target a
        # keypoint, so the closest one is the grasped object.  A proximity
        # vote can be outvoted by a nearby other object's keypoints.
        dists = np.linalg.norm(positions - grasp_center, axis=1)
        j = int(np.argmin(dists))
        if dists[j] < 0.15:
            self._grasped_object_id = self._keypoint_objects[j]
            for i, obj in enumerate(self._keypoint_objects):
                if obj == self._grasped_object_id:
                    self._inhand_kp[i] = T_ee_inv @ np.append(positions[i], 1.0)
        else:
            print(f'[env] held object could not be bound to a keypoint '
                  f'(nearest at {dists[j]:.3f} m)')
        # Held-object collision cloud from the fresh observation.
        pts = obs['points'].reshape(-1, 3)
        keep = (np.isfinite(pts).all(axis=1)
                & (np.linalg.norm(pts - grasp_center, axis=1) < 0.07)
                & (pts[:, 2] > self.table_z + 0.005))
        pts = pts[keep]
        if len(pts) > 100:
            pts = pts[np.random.default_rng(0).choice(len(pts), 100, replace=False)]
        if len(pts):
            self._held_points_ee = pts @ T_ee_inv[:3, :3].T + T_ee_inv[:3, 3]

    def get_last_og_gripper_action(self):
        return 1.0 if self._gripper_open_cmd else 0.0

    def get_gripper_open_action(self):
        return -1.0

    def get_gripper_close_action(self):
        return 1.0

    def get_gripper_null_action(self):
        return 0.0

    # ------------------------------------------------------------ misc

    def compute_target_delta_ee(self, target_pose):
        target_pos, target_xyzw = target_pose[:3], target_pose[3:]
        ee_pose = self.get_ee_pose()
        pos_diff = np.linalg.norm(ee_pose[:3] - target_pos)
        rot_diff = angle_between_quats(ee_pose[3:7], target_xyzw)
        return pos_diff, rot_diff

    def sleep(self, seconds):
        start = time.time()
        n = max(1, int(seconds / self.control_dt))
        for _ in range(n):
            self._tick()
        remaining = seconds - (time.time() - start)
        if remaining > 0 and not hasattr(self.robot, 'scene'):
            time.sleep(remaining)

    def save_video(self, save_path=None):
        import imageio
        save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'videos')
        os.makedirs(save_dir, exist_ok=True)
        if save_path is None:
            save_path = os.path.join(
                save_dir, f'{datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}.mp4')
        # Real-time playback: fps from the measured frame timestamps (real
        # ticks take much longer than control_dt on hardware).
        if len(self._video_stamps) > 5:
            dts = np.diff(self._video_stamps)
            fps = float(np.clip(1.0 / max(np.median(dts), 1e-3), 1, 30))
        else:
            fps = 1.0 / self.control_dt
        writer = imageio.get_writer(save_path, fps=fps)
        for rgb in self.video_cache:
            writer.append_data(rgb)
        writer.close()
        return save_path
