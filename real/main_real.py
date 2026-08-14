"""Real-robot (and mock dry-run) entry point for ReKep on the Flexiv Rizon 4s.

A faithful fork of upstream main.py: the Main loop, solver calls, stage FSM,
backtracking, grasp/release handling are unchanged.  Only the environment,
IK backend, and component construction differ (no OmniGibson).

Usage (from the repository root):
    python -m real.main_real --instruction "put the red eraser on the blue box" \
        [--robot mock|flexiv] [--camera mock|zed] [--use_cached_query DIR] [--visualize]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from keypoint_proposal import KeypointProposer          # noqa: E402 (upstream)
from constraint_generation import ConstraintGenerator   # noqa: E402 (upstream)
from subgoal_solver import SubgoalSolver                # noqa: E402 (upstream)
from path_solver import PathSolver                      # noqa: E402 (upstream)
from visualizer import Visualizer                       # noqa: E402 (upstream)
import transform_utils as T                             # noqa: E402 (upstream)
from utils import (                                     # noqa: E402 (upstream)
    bcolors,
    get_config,
    load_functions_from_txt,
    get_linear_interpolation_steps,
    spline_interpolate_poses,
    get_callable_grasping_cost_fn,
    print_opt_debug_dict,
)

from real.ik import FlexivIKSolver                      # noqa: E402
from real.real_env import ReKepRealEnv                  # noqa: E402

CONFIG_PATH = os.path.join(os.path.dirname(__file__), 'configs', 'real_config.yaml')


def build_environment(global_config, robot_backend=None, camera_backend=None,
                      dino_model=None):
    env_config = global_config['env']
    robot_backend = robot_backend or env_config['robot']['backend']
    camera_backend = camera_backend or env_config['camera'][0]['backend']
    ik = FlexivIKSolver(reset_joint_pos=env_config['robot']['reset_joint_pos'])

    if robot_backend == 'mock' or camera_backend == 'mock':
        from real.mock_scene import MockScene
        scene = MockScene(global_config['mock_scene'], env_config['gripper'])
    else:
        scene = None

    if robot_backend == 'flexiv':
        from real.robot.flexiv import FlexivRobot
        robot = FlexivRobot(env_config['robot'], env_config['bounds_min'],
                            env_config['bounds_max'])
    elif robot_backend == 'mock':
        from real.robot.mock import MockRobot
        robot = MockRobot(env_config['robot'], env_config['bounds_min'],
                          env_config['bounds_max'], ik, scene)
    else:
        raise ValueError(f'unknown robot backend {robot_backend}')

    if camera_backend == 'zed':
        from real.perception.camera import ZEDCamera
        camera = ZEDCamera(env_config['camera'][0], env_config['table_z'])
    elif camera_backend == 'mock':
        from real.perception.camera import MockCamera
        camera = MockCamera(env_config['camera'][0], scene, env_config['table_z'])
    else:
        raise ValueError(f'unknown camera backend {camera_backend}')

    tracker_backend = env_config['tracker']['backend']
    if tracker_backend == 'oracle':
        assert scene is not None, 'oracle tracker requires the mock scene'
        from real.perception.tracker import OracleTracker
        tracker = OracleTracker(scene)
    elif tracker_backend == 'dinov2':
        from real.perception.tracker import Dinov2Tracker
        tracker = Dinov2Tracker(env_config['tracker'],
                                device=global_config['device'], model=dino_model)
    else:
        raise ValueError(f'unknown tracker backend {tracker_backend}')

    env = ReKepRealEnv(env_config, robot, camera, tracker, ik)
    return env, ik


class Main:

    def __init__(self, visualize=False, robot_backend=None, camera_backend=None):
        global_config = get_config(config_path=CONFIG_PATH)
        self.config = global_config['main']
        self.bounds_min = np.array(self.config['bounds_min'])
        self.bounds_max = np.array(self.config['bounds_max'])
        self.visualize = visualize
        np.random.seed(self.config['seed'])
        torch.manual_seed(self.config['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.config['seed'])
        self.keypoint_proposer = KeypointProposer(global_config['keypoint_proposer'])
        self.constraint_generator = ConstraintGenerator(global_config['constraint_generator'])
        self.env, ik_solver = build_environment(
            global_config, robot_backend, camera_backend,
            dino_model=self.keypoint_proposer.dinov2)
        self.subgoal_solver = SubgoalSolver(global_config['subgoal_solver'], ik_solver,
                                            self.env.reset_joint_pos)
        self.path_solver = PathSolver(global_config['path_solver'], ik_solver,
                                      self.env.reset_joint_pos)
        if self.visualize:
            self.visualizer = Visualizer(global_config['visualizer'], self.env)

    def perform_task(self, instruction, rekep_program_dir=None):
        self.env.reset()
        cam_obs = self.env.get_cam_obs()
        rgb = cam_obs[self.config['vlm_camera']]['rgb']
        points = cam_obs[self.config['vlm_camera']]['points']
        mask = cam_obs[self.config['vlm_camera']]['seg']
        if rekep_program_dir is None:
            keypoints, projected_img = self.keypoint_proposer.get_keypoints(rgb, points, mask)
            print(f'{bcolors.HEADER}Got {len(keypoints)} proposed keypoints{bcolors.ENDC}')
            if self.visualize:
                self.visualizer.show_img(projected_img)
            metadata = {'init_keypoint_positions': keypoints, 'num_keypoints': len(keypoints)}
            rekep_program_dir = self.constraint_generator.generate(projected_img, instruction, metadata)
            print(f'{bcolors.HEADER}Constraints generated{bcolors.ENDC}')
        self._execute(rekep_program_dir)

    def _execute(self, rekep_program_dir):
        with open(os.path.join(rekep_program_dir, 'metadata.json'), 'r') as f:
            self.program_info = json.load(f)
        self.env.register_keypoints(self.program_info['init_keypoint_positions'])
        self.constraint_fns = dict()
        for stage in range(1, self.program_info['num_stages'] + 1):
            stage_dict = dict()
            for constraint_type in ['subgoal', 'path']:
                load_path = os.path.join(rekep_program_dir, f'stage{stage}_{constraint_type}_constraints.txt')
                get_grasping_cost_fn = get_callable_grasping_cost_fn(self.env)
                stage_dict[constraint_type] = (load_functions_from_txt(load_path, get_grasping_cost_fn)
                                               if os.path.exists(load_path) else [])
            self.constraint_fns[stage] = stage_dict

        self.keypoint_movable_mask = np.zeros(self.program_info['num_keypoints'] + 1, dtype=bool)
        self.keypoint_movable_mask[0] = True  # EE is always movable

        self.last_sim_step_counter = -np.inf
        self._update_stage(1)
        while True:
            scene_keypoints = self.env.get_keypoint_positions()
            self.keypoints = np.concatenate([[self.env.get_ee_pos()], scene_keypoints], axis=0)
            self.curr_ee_pose = self.env.get_ee_pose()
            self.curr_joint_pos = self.env.get_arm_joint_postions()
            self.sdf_voxels = self.env.get_sdf_voxels(self.config['sdf_voxel_size'])
            self.collision_points = self.env.get_collision_points()
            # backtracking check
            backtrack = False
            if self.stage > 1:
                path_constraints = self.constraint_fns[self.stage]['path']
                for constraints in path_constraints:
                    violation = constraints(self.keypoints[0], self.keypoints[1:])
                    if violation > self.config['constraint_tolerance']:
                        backtrack = True
                        break
            if backtrack:
                for new_stage in range(self.stage - 1, 0, -1):
                    path_constraints = self.constraint_fns[new_stage]['path']
                    if len(path_constraints) == 0:
                        break
                    all_constraints_satisfied = True
                    for constraints in path_constraints:
                        violation = constraints(self.keypoints[0], self.keypoints[1:])
                        if violation > self.config['constraint_tolerance']:
                            all_constraints_satisfied = False
                            break
                    if all_constraints_satisfied:
                        break
                print(f"{bcolors.HEADER}[stage={self.stage}] backtrack to stage {new_stage}{bcolors.ENDC}")
                self._update_stage(new_stage)
            else:
                if self.last_sim_step_counter == self.env.step_counter:
                    print(f"{bcolors.WARNING}robot did not step forward within last iteration{bcolors.ENDC}")
                next_subgoal = self._get_next_subgoal(from_scratch=self.first_iter)
                next_path = self._get_next_path(next_subgoal, from_scratch=self.first_iter)
                self.first_iter = False
                self.action_queue = next_path.tolist()
                self.last_sim_step_counter = self.env.step_counter

                count = 0
                while len(self.action_queue) > 0 and count < self.config['action_steps_per_iter']:
                    next_action = self.action_queue.pop(0)
                    precise = len(self.action_queue) == 0
                    self.env.execute_action(next_action, precise=precise)
                    count += 1
                if len(self.action_queue) == 0:
                    if self.is_grasp_stage:
                        self._execute_grasp_action()
                    elif self.is_release_stage:
                        self._execute_release_action()
                    if self.stage == self.program_info['num_stages']:
                        self.env.sleep(2.0)
                        save_path = self.env.save_video()
                        print(f"{bcolors.OKGREEN}Video saved to {save_path}\n\n{bcolors.ENDC}")
                        return
                    self._update_stage(self.stage + 1)

    def _get_next_subgoal(self, from_scratch):
        subgoal_constraints = self.constraint_fns[self.stage]['subgoal']
        path_constraints = self.constraint_fns[self.stage]['path']
        subgoal_pose, debug_dict = self.subgoal_solver.solve(self.curr_ee_pose,
                                                             self.keypoints,
                                                             self.keypoint_movable_mask,
                                                             subgoal_constraints,
                                                             path_constraints,
                                                             self.sdf_voxels,
                                                             self.collision_points,
                                                             self.is_grasp_stage,
                                                             self.curr_joint_pos,
                                                             from_scratch=from_scratch)
        subgoal_pose_homo = T.convert_pose_quat2mat(subgoal_pose)
        if self.is_grasp_stage:
            subgoal_pose[:3] += subgoal_pose_homo[:3, :3] @ np.array([-self.config['grasp_depth'] / 2.0, 0, 0])
        debug_dict['stage'] = self.stage
        print_opt_debug_dict(debug_dict)
        if self.visualize:
            self.visualizer.visualize_subgoal(subgoal_pose)
        return subgoal_pose

    def _get_next_path(self, next_subgoal, from_scratch):
        path_constraints = self.constraint_fns[self.stage]['path']
        path, debug_dict = self.path_solver.solve(self.curr_ee_pose,
                                                  next_subgoal,
                                                  self.keypoints,
                                                  self.keypoint_movable_mask,
                                                  path_constraints,
                                                  self.sdf_voxels,
                                                  self.collision_points,
                                                  self.curr_joint_pos,
                                                  from_scratch=from_scratch)
        print_opt_debug_dict(debug_dict)
        processed_path = self._process_path(path)
        if self.visualize:
            self.visualizer.visualize_path(processed_path)
        return processed_path

    def _process_path(self, path):
        full_control_points = np.concatenate([self.curr_ee_pose.reshape(1, -1), path], axis=0)
        num_steps = get_linear_interpolation_steps(full_control_points[0], full_control_points[-1],
                                                   self.config['interpolate_pos_step_size'],
                                                   self.config['interpolate_rot_step_size'])
        dense_path = spline_interpolate_poses(full_control_points, num_steps)
        ee_action_seq = np.zeros((dense_path.shape[0], 8))
        ee_action_seq[:, :7] = dense_path
        ee_action_seq[:, 7] = self.env.get_gripper_null_action()
        return ee_action_seq

    def _update_stage(self, stage):
        self.stage = stage
        self.is_grasp_stage = self.program_info['grasp_keypoints'][self.stage - 1] != -1
        self.is_release_stage = self.program_info['release_keypoints'][self.stage - 1] != -1
        assert self.is_grasp_stage + self.is_release_stage <= 1, "Cannot be both grasp and release stage"
        if self.is_grasp_stage:
            self.env.open_gripper()
        self.action_queue = []
        self._update_keypoint_movable_mask()
        self.first_iter = True

    def _update_keypoint_movable_mask(self):
        for i in range(1, len(self.keypoint_movable_mask)):
            keypoint_object = self.env.get_object_by_keypoint(i - 1)
            self.keypoint_movable_mask[i] = self.env.is_grasping(keypoint_object)

    def _execute_grasp_action(self):
        pregrasp_pose = self.env.get_ee_pose()
        grasp_pose = pregrasp_pose.copy()
        grasp_pose[:3] += T.quat2mat(pregrasp_pose[3:]) @ np.array([self.config['grasp_depth'], 0, 0])
        grasp_action = np.concatenate([grasp_pose, [self.env.get_gripper_close_action()]])
        self.env.execute_action(grasp_action, precise=True)

    def _execute_release_action(self):
        self.env.open_gripper()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--instruction', type=str,
                        default='put the red eraser on top of the blue box')
    parser.add_argument('--robot', type=str, default=None, choices=[None, 'mock', 'flexiv'])
    parser.add_argument('--camera', type=str, default=None, choices=[None, 'mock', 'zed'])
    parser.add_argument('--use_cached_query', type=str, default=None,
                        help='path to a cached rekep program dir (skips VLM + keypoint proposal)')
    parser.add_argument('--visualize', action='store_true')
    args = parser.parse_args()

    main = Main(visualize=args.visualize, robot_backend=args.robot, camera_backend=args.camera)
    try:
        main.perform_task(args.instruction, rekep_program_dir=args.use_cached_query)
    finally:
        # Controlled stop on every exit path (success, exception, Ctrl-C):
        # hold position and leave streaming mode.  The gripper is left as-is
        # on purpose -- auto-opening could drop a held object.
        try:
            main.env.robot.stop()
            main.env.robot.disconnect()
        except Exception as exc:  # noqa: BLE001
            print(f'[main] cleanup failed: {exc}')
